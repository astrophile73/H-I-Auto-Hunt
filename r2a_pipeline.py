#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
R2 A-track pipeline: injection-trained 1D-CNN detection of Galactic H I 21-cm
absorption in MeerKAT MALS DR3 (LSPW_10) spectra, evaluated without leakage
against matched-filter and N-sigma baselines.

Stage 1 (data) is r2_fetch_spectra.py, which writes mals_dr3_spectra/ (spectra
.npz + GALHICAT-matched metadata). This script is Stage 2: it reads that folder
(--data-dir), trains, evaluates, and writes a JSON record (config, library
versions, metrics) plus the model weights to --runs-dir. Every run is
deterministic for a given seed.

Each step of the method is kept runnable, so the ablation ladder can be rebuilt:
  --prep tau_zscore   original notebook baseline (tau, per-spectrum z-score)
  --prep snr          W1: per-channel S/N = csubflux / error
  --split pointing    W3: 70/15/15 split by pointing; threshold set on validation
                      to --target-far; FAR on held-out field spectra; CNN vs
                      matched filter vs N-sigma on identical inputs (W5).
                      Always uses the per-channel S/N input.
  --inject physical   W2: channel-integrated Gaussian lines, GALHICAT widths,
                      off-centre; completeness split into narrow and broad lines
  --gradcam           W5b: 1D Grad-CAM on the top-scoring real test absorber

Configuration behind the reported results (repeat with --seed 1 and --seed 7):
    python r2a_pipeline.py --seed 42 --split pointing --inject physical --gradcam

The --split random modes choose their threshold on the evaluation set and split
randomly. They are kept only as the reproducible pre-fix reference, not as results.
"""
from __future__ import annotations

import os
# Determinism knobs that must be set before CUDA/cuBLAS initialises.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import platform
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import precision_recall_curve, auc
from scipy.special import erf

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "mals_dr3_spectra"
RUNS_DIR = BASE / "r2a_runs"


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    """Seed every RNG the pipeline touches and force deterministic kernels."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only: some ops (e.g. adaptive pooling backward) lack deterministic
    # CUDA kernels; we still pin cudnn + seeds so runs are reproducible.
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def seeded_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


# --------------------------------------------------------------------------- #
# Model (faithful to root main.ipynb cell 12)
# --------------------------------------------------------------------------- #
class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, inputs, targets):
        bce_loss = self.bce(inputs, targets)
        pt = torch.exp(-bce_loss)
        return (self.alpha * (1 - pt) ** self.gamma * bce_loss).mean()


class DilatedResBlock1D(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class HI_Absorber_1DCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial_conv = nn.Conv1d(1, 32, 3, padding=1)
        self.bn_init = nn.BatchNorm1d(32)
        self.layer1 = DilatedResBlock1D(32, dilation=1)
        self.layer2 = DilatedResBlock1D(32, dilation=2)
        self.layer3 = DilatedResBlock1D(32, dilation=4)
        self.global_pool = nn.AdaptiveMaxPool1d(1)  # max-pool preserves 1-channel spikes
        self.fc = nn.Linear(32, 1)

    def forward(self, x):
        x = F.relu(self.bn_init(self.initial_conv(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.global_pool(x).view(x.size(0), -1)
        return self.fc(x)


# --------------------------------------------------------------------------- #
# Data (faithful to root main.ipynb cells 8 + 10)
# --------------------------------------------------------------------------- #
def load_arrays():
    """Load the canonical mals_dr3_spectra meta + flux + error arrays."""
    meta = pd.read_csv(DATA_DIR / "mals_dr3_spectra_meta.csv")
    npz = np.load(DATA_DIR / "mals_dr3_spectra.npz")
    return meta, npz["flux"], npz["error"]


def empty_tau_baselines(meta, flux):
    """tau_zscore mode: label==0 & primary -> tau baselines. [W1 unit bug retained]."""
    mask = (meta["label"] == 0) & (meta["is_group_primary"] == True)  # noqa: E712
    s_cont = meta[mask]["gal_Peak_flux"].values.reshape(-1, 1)  # mJy vs Jy [tau unit bug]
    return -np.log(np.clip(1 + flux[mask] / s_cont, 1e-5, None))


def generate_synthetic_absorber(n_channels, center, base_sigma, base_snr):
    x = np.arange(n_channels)
    profile = np.zeros(n_channels)
    n_components = np.random.choice([1, 2, 3], p=[0.5, 0.3, 0.2])
    for _ in range(n_components):
        comp_center = center + np.random.uniform(-3.0, 3.0)
        comp_sigma = base_sigma * np.random.uniform(0.5, 2.0)
        comp_snr = base_snr * np.random.uniform(0.3, 1.0)
        profile += comp_snr * np.exp(-0.5 * ((x - comp_center) / comp_sigma) ** 2)
    return profile


def create_balanced_dataset_snr_space(tau_baselines):
    """[W2] injection in z-scored S/N space; ~50% sub-channel delta spikes."""
    n_samples, n_channels = tau_baselines.shape
    n_inject = n_samples // 2
    indices = np.random.permutation(n_samples)
    inject_idx = indices[:n_inject]

    X = np.clip(tau_baselines.copy(), -2.0, 10.0)
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True) + 1e-8
    X = (X - mean) / std

    y = np.zeros(n_samples, dtype=int)
    y[inject_idx] = 1

    centers = np.round(np.random.uniform(40, 140, n_inject)).astype(int)
    sigmas = np.where(
        np.random.rand(n_inject) > 0.5,
        np.random.uniform(0.1, 0.8, n_inject),
        np.random.uniform(1.0, 8.0, n_inject),
    )
    snr_maxes = np.random.uniform(3.0, 15.0, n_inject)

    for i, idx in enumerate(inject_idx):
        signal = generate_synthetic_absorber(n_channels, centers[i], sigmas[i], snr_maxes[i])
        if np.max(signal) < (0.5 * snr_maxes[i]):
            signal[centers[i]] = snr_maxes[i]
        X[idx] += signal
    return X, y, inject_idx


def process_to_tau_normalized(flux_array, peak_flux_array):
    """Real-data prep for evaluation (faithful to cell 17; clip -1..2 then z-score)."""
    s_cont = peak_flux_array.values.reshape(-1, 1)
    tau = -np.log(np.clip(1 + flux_array / s_cont, 1e-5, None))
    tau = np.clip(tau, -1.0, 2.0)
    mean = np.mean(tau, axis=1, keepdims=True)
    std = np.std(tau, axis=1, keepdims=True) + 1e-8
    return (tau - mean) / std


# --------------------------------------------------------------------------- #
# W1: per-channel S/N preprocessing + S/N-space injection (Raj, 2026-11-26)
# --------------------------------------------------------------------------- #
SNR_CLIP = 50.0  # tame residual RFI spikes; well outside real lines (~-7 sigma)


def preprocess_snr(flux_array, error_array):
    """Per-channel S/N = csubflux/error. Unitless -> no tau unit bug.
    Flagged channels (non-finite flux/err or err<=0) are masked to 0 (noise-
    equivalent); NO interpolation. Returns (snr, mask_fraction_per_row)."""
    flux = np.asarray(flux_array, dtype=np.float64)
    err = np.asarray(error_array, dtype=np.float64)
    valid = np.isfinite(flux) & np.isfinite(err) & (err > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where(valid, flux / np.where(valid, err, 1.0), 0.0)
    snr = np.clip(snr, -SNR_CLIP, SNR_CLIP).astype(np.float32)
    mask_frac = 1.0 - valid.mean(axis=1)
    return snr, mask_frac


def inject_snr(snr_baselines):
    """[W1 representation; W2 will make injection physical] Inject absorption as a
    SUBTRACTED positive profile -> a NEGATIVE dip, matching real continuum-
    subtracted absorption. Profile distribution kept identical to the baseline
    (centers U(40,140); ~50% sub-channel deltas; peak S/N U(3,15))."""
    n_samples, n_channels = snr_baselines.shape
    n_inject = n_samples // 2
    inject_idx = np.random.permutation(n_samples)[:n_inject]
    X = snr_baselines.copy()
    y = np.zeros(n_samples, dtype=int)
    y[inject_idx] = 1

    centers = np.round(np.random.uniform(40, 140, n_inject)).astype(int)
    sigmas = np.where(
        np.random.rand(n_inject) > 0.5,
        np.random.uniform(0.1, 0.8, n_inject),
        np.random.uniform(1.0, 8.0, n_inject),
    )
    snr_maxes = np.random.uniform(3.0, 15.0, n_inject)
    for i, idx in enumerate(inject_idx):
        signal = generate_synthetic_absorber(n_channels, centers[i], sigmas[i], snr_maxes[i])
        if np.max(signal) < (0.5 * snr_maxes[i]):
            signal[centers[i]] = snr_maxes[i]
        X[idx] -= signal.astype(np.float32)  # SUBTRACT -> negative dip
    return X, y, inject_idx


# --------------------------------------------------------------------------- #
# W2: physical injection -- channel-integrated Gaussians, GALHICAT widths, off-centre
# --------------------------------------------------------------------------- #
FWHM_TO_SIGMA = 1.0 / 2.35482004503


def physical_profile(vel, v0, fwhm_kms, peak):
    """A velocity Gaussian of given FWHM centred at v0, INTEGRATED over each channel
    (the channel response), peak-normalised to `peak`. This is the channel-convolution
    the notebook injection lacked; for FWHM < channel it correctly concentrates the line
    in ~1 channel with the right shape instead of a delta spike."""
    sigma = max(fwhm_kms * FWHM_TO_SIGMA, 1e-3)
    dv = np.gradient(vel)
    s2 = sigma * np.sqrt(2.0)
    integ = erf((vel + dv / 2 - v0) / s2) - erf((vel - dv / 2 - v0) / s2)
    m = integ.max()
    if m <= 0:
        prof = np.zeros_like(vel)
        prof[int(np.argmin(np.abs(vel - v0)))] = 1.0
    else:
        prof = integ / m
    return (peak * prof).astype(np.float32)


def inject_physical(base_snr, vel_arr, widths_pool, seed):
    """[W2] Train-time injection: 1-3 physical components, widths bootstrapped from the
    GALHICAT confirmed-absorber FWHM distribution, centres OFF-CENTRE (uniform across the
    in-band velocity range, not just the middle)."""
    rng = np.random.default_rng(seed + 11)
    n, C = base_snr.shape
    n_inject = n // 2
    inject_idx = rng.permutation(n)[:n_inject]
    X = base_snr.copy()
    y = np.zeros(n, dtype=int)
    y[inject_idx] = 1
    for k in inject_idx:
        vel = vel_arr[k]
        lo, hi = vel[15], vel[C - 15]
        v_lo, v_hi = (lo, hi) if lo < hi else (hi, lo)
        n_comp = int(rng.choice([1, 2, 3], p=[0.6, 0.3, 0.1]))
        prof = np.zeros(C, dtype=np.float32)
        for _ in range(n_comp):
            v0 = rng.uniform(v_lo, v_hi)
            fw = float(rng.choice(widths_pool))
            pk = rng.uniform(3.0, 15.0)
            prof += physical_profile(vel, v0, fw, pk)
        X[k] -= prof
    return X, y, inject_idx


# --------------------------------------------------------------------------- #
# Train / evaluate
# --------------------------------------------------------------------------- #
def train(model, X, y, seed, epochs, lr, batch_size, device):
    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
    yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    ds = TensorDataset(Xt, yt)
    n_train = int(0.8 * len(ds))
    tr, va = random_split(ds, [n_train, len(ds) - n_train],
                          generator=seeded_generator(seed))
    tl = DataLoader(tr, batch_size=batch_size, shuffle=True,
                    generator=seeded_generator(seed + 1), num_workers=0)
    vl = DataLoader(va, batch_size=batch_size, shuffle=False, num_workers=0)

    criterion = FocalLoss(alpha=0.25, gamma=2.0)
    opt = optim.Adam(model.parameters(), lr=lr)
    model.to(device)

    history = []
    for ep in range(epochs):
        model.train()
        tr_loss = 0.0
        for bx, by in tl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            tr_loss += loss.item()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for bx, by in vl:
                bx, by = bx.to(device), by.to(device)
                pred = (model(bx) > 0).float()
                correct += (pred == by).sum().item()
                total += by.size(0)
        history.append({"epoch": ep + 1, "train_loss": tr_loss / len(tl),
                        "val_acc": correct / total})
        print(f"Epoch {ep+1}/{epochs} | train_loss {tr_loss/len(tl):.4f} "
              f"| val_acc {correct/total*100:.2f}%")
    return history


def evaluate(model, meta, flux, error, prep, device):
    tp_mask = (meta["label"] == 1) & (meta["is_group_primary"] == True)  # noqa: E712
    hn_mask = (meta["label"] == -1) & (meta["is_group_primary"] == True)  # noqa: E712
    if prep == "snr":
        X_tp, _ = preprocess_snr(flux[tp_mask], error[tp_mask])
        X_hn, _ = preprocess_snr(flux[hn_mask], error[hn_mask])
    else:
        X_tp = process_to_tau_normalized(flux[tp_mask], meta[tp_mask]["gal_Peak_flux"])
        X_hn = process_to_tau_normalized(flux[hn_mask], meta[hn_mask]["gal_Peak_flux"])
    model.eval()
    with torch.no_grad():
        tp_logit = model(torch.tensor(X_tp, dtype=torch.float32).unsqueeze(1).to(device)).cpu().numpy().ravel()
        hn_logit = model(torch.tensor(X_hn, dtype=torch.float32).unsqueeze(1).to(device)).cpu().numpy().ravel()

    recall0 = float(np.mean(tp_logit > 0))        # real-absorber recall @ logit 0
    reject0 = float(np.mean(hn_logit <= 0))       # artefact rejection @ logit 0
    y_true = np.concatenate([np.ones_like(tp_logit), np.zeros_like(hn_logit)])
    y_score = np.concatenate([tp_logit, hn_logit])
    prec, rec, thr = precision_recall_curve(y_true, y_score)
    pr_auc = float(auc(rec, prec))
    # [W4] threshold selected on this same TP+HN set -- documented leak:
    idx = np.where(prec >= 0.95)[0]
    thr95 = float(thr[idx[0]]) if len(idx) and idx[0] < len(thr) else None
    tpr95 = float(rec[idx[0]]) if len(idx) else None
    return {
        "n_tp": int(tp_mask.sum()), "n_hn": int(hn_mask.sum()),
        "recall_at_logit0": recall0, "artefact_rejection_at_logit0": reject0,
        "pr_auc_tp_vs_hn": pr_auc,
        "leaky_threshold_at_prec0.95": thr95, "leaky_tpr_at_prec0.95": tpr95,
    }


# --------------------------------------------------------------------------- #
# W3: leakage-free split BY POINTING + real FAR on held-out field negatives
# --------------------------------------------------------------------------- #
REST_FREQ_MHZ = 1420.405751  # H I 21-cm


def pointing_split(meta, seed, fracs=(0.70, 0.15, 0.15)):
    pts = np.array(sorted(meta["pointing_name"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(pts)
    n = len(pts)
    n_tr = int(round(fracs[0] * n))
    n_va = int(round(fracs[1] * n))
    return (set(pts[:n_tr]), set(pts[n_tr:n_tr + n_va]), set(pts[n_tr + n_va:]))


def _snr_of(meta, flux, error, row_mask):
    X, _ = preprocess_snr(flux[row_mask.values], error[row_mask.values])
    return X


def _score(model, X, device):
    model.eval()
    with torch.no_grad():
        t = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(device)
        return model(t).cpu().numpy().ravel()


def _train_full(model, X, y, seed, epochs, lr, batch_size, device):
    """Train on ALL synthetic train data (val/threshold come from the pointing val set)."""
    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
    yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    dl = DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=True,
                    generator=seeded_generator(seed + 1), num_workers=0)
    criterion = FocalLoss(alpha=0.25, gamma=2.0)
    opt = optim.Adam(model.parameters(), lr=lr)
    model.to(device)
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for bx, by in dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            tot += loss.item()
        print(f"  epoch {ep+1}/{epochs} | train_loss {tot/len(dl):.4f}")


def matched_filter_scores(X, sigmas=(0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)):
    """[W5 baseline] Matched-filter bank over Gaussian widths. X is per-channel S/N
    (noise ~N(0,1)); each template is L2-normalised so its white-noise response has
    unit variance. Absorption is a NEGATIVE dip -> detection statistic = deepest
    (most negative) response across position, maximised over the width bank."""
    N, _ = X.shape
    best = np.full(N, -np.inf, dtype=np.float64)
    for s in sigmas:
        half = int(np.ceil(4 * s))
        j = np.arange(-half, half + 1)
        h = np.exp(-0.5 * (j / s) ** 2)
        h = h / np.linalg.norm(h)
        resp = np.empty_like(X, dtype=np.float64)
        for n in range(N):
            resp[n] = np.correlate(X[n], h, mode="same")
        np.maximum(best, -resp.min(axis=1), out=best)
    return best


def make_gradcam(model, x_snr, vel, device, out_path, title=""):
    """[W5b] 1D Grad-CAM on the last dilated block for a REAL recovered absorber.
    Verifies the network attends to the absorption dip, not artefacts/edges."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    model.eval()
    x = torch.tensor(x_snr, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    captured = {}

    def fhook(m, i, o):
        o.retain_grad()
        captured["A"] = o
    h = model.layer3.register_forward_hook(fhook)
    logit = model(x)
    model.zero_grad()
    logit.backward()
    A = captured["A"]
    w = A.grad.mean(dim=2, keepdim=True)                 # GAP of gradients -> channel weights
    cam = torch.relu((w * A).sum(dim=1)).squeeze(0).detach().cpu().numpy()
    h.remove()
    cam = cam / (cam.max() + 1e-9)
    dip_ch = int(np.argmin(x_snr))
    cam_ch = int(np.argmax(cam))

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(vel, x_snr, color="#222222", lw=1.0)
    ax.axhline(0, color="#999999", lw=0.5)
    ax.axvline(vel[dip_ch], color="#2e86ab", ls="--", lw=0.9)
    ax2 = ax.twinx()
    ax2.fill_between(vel, 0, cam, color="#d1495b", alpha=0.35)
    ax2.set_ylim(0, 1.05)
    ax2.set_yticks([])
    ax.set_xlabel("LSRK velocity (km/s)")
    ax.set_ylabel("per-channel S/N")
    ax.set_title(f"{title}  logit={logit.item():.2f}  dip@{vel[dip_ch]:.0f}  CAM@{vel[cam_ch]:.0f} km/s")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return {"source": title, "logit": float(logit.item()), "dip_channel": dip_ch,
            "cam_peak_channel": cam_ch, "sep_channels": int(abs(dip_ch - cam_ch)),
            "sep_kms": float(abs(vel[dip_ch] - vel[cam_ch]))}


def run_w3(meta, flux, error, args, device):
    train_pts, val_pts, test_pts = pointing_split(meta, args.seed)
    assert not (train_pts & val_pts) and not (train_pts & test_pts) and not (val_pts & test_pts)
    prim = meta["is_group_primary"] == True  # noqa: E712
    clean = prim & (meta["gal_n_comp"] == 0)          # F2-correct field negatives
    conf = prim & (meta["label"] == 1)                # confirmed absorbers
    hard = prim & (meta["label"] == -1)               # artefacts
    inpt = meta["pointing_name"].isin
    # leakage assert: no spec_group spans splits (guaranteed by pointing, verified anyway)
    sg = meta.groupby("spec_group")["pointing_name"].nunique()
    assert int((sg > 1).sum()) == 0, "a spec_group spans multiple pointings!"

    VEL = np.load(DATA_DIR / "mals_dr3_spectra.npz")["velocity"]
    # GALHICAT confirmed-absorber FWHM distribution -> physical width prior
    widths_pool = meta.loc[conf.values, "gal_delta_v"].dropna().to_numpy()

    # --- training: synthetic injections into TRAIN clean negatives only ---
    tr_clean = clean & inpt(train_pts)
    base_tr = _snr_of(meta, flux, error, tr_clean)
    print(f"Split (pointings): train {len(train_pts)} / val {len(val_pts)} / test {len(test_pts)}")
    if args.inject == "physical":
        vel_tr = VEL[tr_clean.values]
        X_tr, y_tr, _ = inject_physical(base_tr, vel_tr, widths_pool, args.seed)
    else:
        X_tr, y_tr, _ = inject_snr(base_tr)
    print(f"Train clean negs: {base_tr.shape[0]} -> balanced {X_tr.shape} ({args.inject}), "
          f"counts {np.bincount(y_tr).tolist()}")
    model = HI_Absorber_1DCNN()
    _train_full(model, X_tr, y_tr, args.seed, args.epochs, args.lr, args.batch_size, device)

    # --- S/N arrays for each held-out group (computed once, shared by all detectors) ---
    te_neg_mask = clean & inpt(test_pts)
    Xva_neg = _snr_of(meta, flux, error, clean & inpt(val_pts))
    Xva_pos = _snr_of(meta, flux, error, conf & inpt(val_pts))
    Xte_pos = _snr_of(meta, flux, error, conf & inpt(test_pts))
    Xte_neg = _snr_of(meta, flux, error, te_neg_mask)
    Xte_hn = _snr_of(meta, flux, error, hard & inpt(test_pts))

    # bandwidth per spectrum (for FAR per MHz) from the actual velocity grid
    vel = np.load(DATA_DIR / "mals_dr3_spectra.npz")["velocity"]
    if vel.ndim == 1:
        v_span = float(abs(vel[-1] - vel[0]))
    else:
        v_span = float(np.median(np.abs(vel[:, -1] - vel[:, 0])))
    mhz_per_spec = REST_FREQ_MHZ * v_span / 299792.458

    # shared injected test spectra (same realisations scored by EVERY detector) [W5 fairness]
    snr_points = (2, 3, 4, 5, 6, 8, 10, 12)
    rng = np.random.default_rng(args.seed + 7)
    if args.inject == "physical":
        # W2: physical dips, OFF-centre, widths from GALHICAT; split narrow (CNM) vs broad (WNM)
        VEL_te = VEL[te_neg_mask.values]
        pools = {"narrow": widths_pool[widths_pool < 15], "broad": widths_pool[widths_pool > 30]}
        inj_sets = {}  # (class, snr) -> injected test array
        for cls, pool in pools.items():
            for s in snr_points:
                Xi = Xte_neg.copy()
                for i in range(Xi.shape[0]):
                    vel = VEL_te[i]
                    lo, hi = vel[15], vel[len(vel) - 15]
                    v0 = rng.uniform(min(lo, hi), max(lo, hi))
                    Xi[i] -= physical_profile(vel, v0, float(rng.choice(pool)), s)
                inj_sets[(cls, s)] = Xi
    else:
        xax = np.arange(Xte_neg.shape[1])
        injected = {}
        for s in snr_points:
            Xi = Xte_neg.copy()
            ctr = rng.integers(40, 140, Xte_neg.shape[0])
            for i in range(Xte_neg.shape[0]):
                Xi[i] -= (s * np.exp(-0.5 * ((xax - ctr[i]) / 2.0) ** 2)).astype(np.float32)
            injected[s] = Xi

    def prauc(pos, neg):
        yt = np.concatenate([np.ones_like(pos), np.zeros_like(neg)])
        ys = np.concatenate([pos, neg])
        p, r, _ = precision_recall_curve(yt, ys)
        return float(auc(r, p))

    def score(kind, X):
        if kind == "cnn":
            return _score(model, X, device)
        if kind == "mf":
            return matched_filter_scores(X)
        return -X.min(axis=1)  # nsigma: deepest single channel (simple thresholding)

    # --- CNN vs matched-filter vs N-sigma, identical split/threshold-policy/injections ---
    detectors = {}
    for kind in ("cnn", "mf", "nsigma"):
        s_va_neg = score(kind, Xva_neg)
        thr = float(np.quantile(s_va_neg, 1.0 - args.target_far))  # threshold on VAL only
        s_te_pos = score(kind, Xte_pos)
        s_te_neg = score(kind, Xte_neg)
        s_te_hn = score(kind, Xte_hn)
        far_spec = float(np.mean(s_te_neg > thr))
        if args.inject == "physical":
            comp = {cls: {str(s): float(np.mean(score(kind, inj_sets[(cls, s)]) > thr))
                          for s in snr_points} for cls in ("narrow", "broad")}
        else:
            comp = {str(s): float(np.mean(score(kind, injected[s]) > thr)) for s in snr_points}
        detectors[kind] = {
            "val_threshold": thr,
            "test_recall_at_thr": float(np.mean(s_te_pos > thr)),
            "test_FAR_per_spectrum": far_spec,
            "test_FAR_per_MHz": far_spec / mhz_per_spec,
            "test_artefact_rejection_at_thr": float(np.mean(s_te_hn <= thr)),
            "test_PRAUC_pos_vs_fieldnoise": prauc(s_te_pos, s_te_neg),
            "test_PRAUC_pos_vs_artefacts": prauc(s_te_pos, s_te_hn),
            "completeness_vs_snr": comp,
        }

    metrics = {
        "target_far_per_spec_on_val": args.target_far,
        "mhz_per_spectrum": mhz_per_spec,
        "n_test_pos": int(len(Xte_pos)), "n_test_cleanneg": int(len(Xte_neg)),
        "n_test_hardneg": int(len(Xte_hn)),
        "detectors": detectors,
    }
    counts = {"train_pointings": len(train_pts), "val_pointings": len(val_pts),
              "test_pointings": len(test_pts), "train_clean_neg": int(base_tr.shape[0]),
              "val_pos": int(len(Xva_pos)), "val_clean_neg": int(len(Xva_neg))}
    print("W3+W5 metrics:", json.dumps(metrics, indent=2))
    return model, metrics, counts


def main():
    global DATA_DIR, RUNS_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-dir", default=str(DATA_DIR),
                    help="folder written by r2_fetch_spectra.py (default: ./mals_dr3_spectra)")
    ap.add_argument("--runs-dir", default=str(RUNS_DIR),
                    help="where run records and model weights are written (default: ./r2a_runs)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--prep", choices=["tau_zscore", "snr"], default="tau_zscore",
                    help="tau_zscore = locked baseline; snr = W1 per-channel S/N")
    ap.add_argument("--split", choices=["random", "pointing"], default="random",
                    help="random = leaky baseline eval; pointing = W3 leakage-free + real FAR")
    ap.add_argument("--target-far", type=float, default=0.01,
                    help="W3: target FAR/spectrum on validation used to set the test threshold")
    ap.add_argument("--inject", choices=["snr", "physical"], default="snr",
                    help="W3 train/completeness injection: snr = W1 style; physical = W2 "
                         "(channel-integrated Gaussians, GALHICAT widths, off-centre, width-split completeness)")
    ap.add_argument("--gradcam", action="store_true",
                    help="W5b: also save a 1D Grad-CAM on the highest-scoring real TEST absorber")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    DATA_DIR = Path(args.data_dir).resolve()
    RUNS_DIR = Path(args.runs_dir).resolve()
    if args.split == "pointing":
        tag = args.tag or ("w2_physical" if args.inject == "physical" else "w3_pointing_snr")
    else:
        tag = args.tag or (f"w1_{args.prep}" if args.prep == "snr" else "baseline_seedfix")

    set_seed(args.seed)
    device = torch.device(args.device)
    prep_used = "snr" if args.split == "pointing" else args.prep
    print(f"Device: {device} | seed: {args.seed} | prep: {prep_used} | split: {args.split} "
          f"| inject: {args.inject if args.split == 'pointing' else '-'}")

    meta, flux, error = load_arrays()

    if args.split == "pointing":
        model, metrics, counts = run_w3(meta, flux, error, args, device)
        RUNS_DIR.mkdir(exist_ok=True)
        if args.gradcam:
            _, _, te_pts = pointing_split(meta, args.seed)
            gmask = (meta["is_group_primary"] == True) & (meta["label"] == 1) & \
                    meta["pointing_name"].isin(te_pts)  # noqa: E712
            Xg, _ = preprocess_snr(flux[gmask.values], error[gmask.values])
            VELg = np.load(DATA_DIR / "mals_dr3_spectra.npz")["velocity"][gmask.values]
            namesg = meta.loc[gmask.values, "source_name"].to_numpy()
            sc = _score(model, Xg, device)
            j = int(np.argmax(sc))
            gc = make_gradcam(model, Xg[j], VELg[j], device,
                              RUNS_DIR / f"gradcam_{tag}_seed{args.seed}.png", str(namesg[j]))
            metrics["gradcam"] = gc
            print("Grad-CAM:", json.dumps(gc))
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        record = {
            "tag": tag, "utc": stamp,
            "config": {"seed": args.seed, "epochs": args.epochs, "lr": args.lr,
                       "batch_size": args.batch_size, "device": str(device),
                       "prep": "snr", "split": "pointing", "inject": args.inject,
                       "target_far": args.target_far, "focal_alpha": 0.25, "focal_gamma": 2.0},
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "numpy": np.__version__, "pandas": pd.__version__},
            "split_counts": counts, "metrics": metrics,
        }
        out_json = RUNS_DIR / f"{tag}_seed{args.seed}.json"
        out_json.write_text(json.dumps(record, indent=2))
        torch.save(model.state_dict(), RUNS_DIR / f"{tag}_seed{args.seed}.pth")
        print(f"Wrote {out_json}")
        return

    qc = {}
    if args.prep == "snr":
        emask = (meta["label"] == 0) & (meta["is_group_primary"] == True)  # noqa: E712
        base, mask_frac = preprocess_snr(flux[emask], error[emask])
        # QC: clean noise should be ~N(0,1); real absorbers should have deep -ve channels
        qc = {"baseline_snr_median": float(np.median(base)),
              "baseline_snr_std": float(np.std(base)),
              "baseline_mask_frac_mean": float(mask_frac.mean()),
              "baseline_min_channel_median": float(np.median(base.min(axis=1)))}
        tp_m = (meta["label"] == 1) & (meta["is_group_primary"] == True)  # noqa: E712
        tp_snr, _ = preprocess_snr(flux[tp_m], error[tp_m])
        qc["TP_min_channel_median"] = float(np.median(tp_snr.min(axis=1)))
        print(f"QC: baseline S/N median={qc['baseline_snr_median']:.3f} "
              f"std={qc['baseline_snr_std']:.3f} mask={qc['baseline_mask_frac_mean']*100:.2f}% | "
              f"min-ch median: baseline={qc['baseline_min_channel_median']:.2f} "
              f"TP={qc['TP_min_channel_median']:.2f}")
        X, y, _ = inject_snr(base)
    else:
        base = empty_tau_baselines(meta, flux)
        X, y, _ = create_balanced_dataset_snr_space(base)
    print(f"Baselines: {base.shape[0]} x {base.shape[1]} | balanced {X.shape}, "
          f"counts {np.bincount(y).tolist()}")

    model = HI_Absorber_1DCNN()
    history = train(model, X, y, args.seed, args.epochs, args.lr, args.batch_size, device)
    metrics = evaluate(model, meta, flux, error, args.prep, device)
    print("Eval:", json.dumps(metrics, indent=2))

    RUNS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    record = {
        "tag": tag, "utc": stamp,
        "config": {"seed": args.seed, "epochs": args.epochs, "lr": args.lr,
                   "batch_size": args.batch_size, "device": str(device),
                   "prep": args.prep, "focal_alpha": 0.25, "focal_gamma": 2.0},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "data": {"n_baselines": int(base.shape[0]), "n_channels": int(base.shape[1])},
        "qc": qc, "history": history, "metrics": metrics,
    }
    out_json = RUNS_DIR / f"{tag}_seed{args.seed}.json"
    out_json.write_text(json.dumps(record, indent=2))
    torch.save(model.state_dict(), RUNS_DIR / f"{tag}_seed{args.seed}.pth")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
