#!/usr/bin/env python
"""
Validity checks for the H-I-Auto-Hunt v1.0.0 results (no retraining needed).

Reuses the released CNN weights (r2a_runs/w2_physical_seed{42,1,7}.pth), the same
pointing splits, and the same injected test realisations as r2a_pipeline.py, then:

  1. Locates the val field-spectrum outliers that set the classical thresholds
     (where in the band, how deep) -- the 1% thresholds are ~5.6-6.0 sigma, while
     white Gaussian noise over 180 channels gives ~3.9 (N-sigma) / ~4.0 (MF bank).
  2. Re-scores matched filter and N-sigma with the SAME channel prior the CNN was
     trained with (lines never within 15 channels of an edge) and with robust
     per-spectrum noise normalisation (1.4826 * MAD).
  3. Reports real-absorber recall with Wilson 95% CIs and a paired McNemar test
     (CNN vs each baseline, same absorbers).
  4. Optionally (--train-widths-only) rebuilds the width prior from TRAIN pointings
     only, to remove the test-label width leak.

Usage:
    python validity_checks.py --data-dir mals_dr3_spectra --seeds 42 1 7
Writes validity_checks.json next to this script.

Result (v2.0.0, validity_checks.json): the edge hypothesis in item 2 is not borne out.
The threshold-setting outliers are all within 50 km/s of zero velocity and none lies in
the edge channels, so the edge-excluded variants equal the released ones. vzero_checks.py
follows up on the zero-velocity dips.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest

import r2a_pipeline as P

EDGE = 15
SNR_POINTS = (2, 3, 4, 5, 6, 8, 10, 12)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def mcnemar(a, b):
    """Exact paired test on boolean detection vectors a, b (same items)."""
    n01 = int(np.sum(~a & b))
    n10 = int(np.sum(a & ~b))
    n = n01 + n10
    p = binomtest(n10, n, 0.5).pvalue if n else 1.0
    return {"cnn_only": n10, "baseline_only": n01, "p_value": float(p)}


def robust_norm(X):
    med = np.median(X, axis=1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(X - med), axis=1, keepdims=True) + 1e-8
    return (X - med) / mad


def mf_scores(X, inner=False, sigmas=(0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)):
    N, C = X.shape
    lo, hi = (EDGE, C - EDGE) if inner else (0, C)
    best = np.full(N, -np.inf)
    arg = np.zeros(N, dtype=int)
    for s in sigmas:
        half = int(np.ceil(4 * s))
        j = np.arange(-half, half + 1)
        h = np.exp(-0.5 * (j / s) ** 2)
        h /= np.linalg.norm(h)
        resp = np.stack([np.correlate(x, h, mode="same") for x in X])[:, lo:hi]
        sc = -resp.min(axis=1)
        better = sc > best
        arg[better] = resp.argmin(axis=1)[better] + lo
        best = np.maximum(best, sc)
    return best, arg


def ns_scores(X, inner=False):
    C = X.shape[1]
    lo, hi = (EDGE, C - EDGE) if inner else (0, C)
    sub = X[:, lo:hi]
    return -sub.min(axis=1), sub.argmin(axis=1) + lo


def run_seed(seed, meta, flux, error, VEL, device, train_widths_only):
    P.set_seed(seed)
    tr_pts, va_pts, te_pts = P.pointing_split(meta, seed)
    prim = meta["is_group_primary"] == True  # noqa: E712
    clean = prim & (meta["gal_n_comp"] == 0)
    conf = prim & (meta["label"] == 1)
    hard = prim & (meta["label"] == -1)
    inp = meta["pointing_name"].isin

    wmask = conf & inp(tr_pts) if train_widths_only else conf
    widths = meta.loc[wmask.values, "gal_delta_v"].dropna().to_numpy()

    snr = lambda m: P.preprocess_snr(flux[m.values], error[m.values])[0]  # noqa: E731
    te_neg_mask = clean & inp(te_pts)
    Xva_neg, Xte_pos = snr(clean & inp(va_pts)), snr(conf & inp(te_pts))
    Xte_neg, Xte_hn = snr(te_neg_mask), snr(hard & inp(te_pts))

    # Identical injected realisations to r2a_pipeline.run_w3 (same RNG call order).
    rng = np.random.default_rng(seed + 7)
    VEL_te = VEL[te_neg_mask.values]
    pools = {"narrow": widths[widths < 15], "broad": widths[widths > 30]}
    inj = {}
    for cls, pool in pools.items():
        for s in SNR_POINTS:
            Xi = Xte_neg.copy()
            for i in range(Xi.shape[0]):
                v = VEL_te[i]
                lo, hi = v[EDGE], v[len(v) - EDGE]
                v0 = rng.uniform(min(lo, hi), max(lo, hi))
                Xi[i] -= P.physical_profile(v, v0, float(rng.choice(pool)), s)
            inj[(cls, s)] = Xi

    model = P.HI_Absorber_1DCNN()
    model.load_state_dict(torch.load(P.RUNS_DIR / f"w2_physical_seed{seed}.pth", map_location=device))
    model.to(device)

    def score(kind, X):
        if kind == "cnn":
            return P._score(model, X, device), None
        if kind == "mf":
            return mf_scores(X)
        if kind == "mf_inner":
            return mf_scores(X, inner=True)
        if kind == "mf_robust_inner":
            return mf_scores(robust_norm(X), inner=True)
        if kind == "nsigma":
            return ns_scores(X)
        if kind == "nsigma_robust_inner":
            return ns_scores(robust_norm(X), inner=True)
        raise ValueError(kind)

    kinds = ("cnn", "mf", "mf_inner", "mf_robust_inner", "nsigma", "nsigma_robust_inner")
    out, det_pos = {}, {}
    for k in kinds:
        s_va, arg_va = score(k, Xva_neg)
        thr = float(np.quantile(s_va, 0.99))
        s_pos = score(k, Xte_pos)[0]
        det_pos[k] = s_pos > thr
        n = len(s_pos)
        kpos = int(det_pos[k].sum())
        res = {
            "val_threshold": thr,
            "recall": kpos / n, "recall_wilson95": wilson(kpos, n),
            "FAR_per_spectrum": float(np.mean(score(k, Xte_neg)[0] > thr)),
            "artefact_rejection": float(np.mean(score(k, Xte_hn)[0] <= thr)),
            "completeness": {c: {str(s): float(np.mean(score(k, inj[(c, s)])[0] > thr))
                                 for s in SNR_POINTS} for c in pools},
        }
        if arg_va is not None:
            # Where do the val outliers that set this threshold sit?
            top = s_va > thr
            ch = arg_va[top]
            vel_va = VEL[(clean & inp(va_pts)).values]
            v_at = vel_va[np.where(top)[0], ch] if top.any() else np.array([])
            res["val_outliers"] = {
                "n": int(top.sum()),
                "frac_in_edge_15ch": float(np.mean((ch < EDGE) | (ch >= Xva_neg.shape[1] - EDGE))) if top.any() else None,
                "frac_within_50kms_of_v0": float(np.mean(np.abs(v_at) < 50)) if top.any() else None,
                "velocities_kms": [round(float(x), 1) for x in v_at],
                "source_names": meta.loc[(clean & inp(va_pts)).values, "source_name"].to_numpy()[top].tolist(),
            }
        out[k] = res
    # Sanity: CNN completeness here must match the released run record.
    rec = json.loads((P.RUNS_DIR / f"w2_physical_seed{seed}.json").read_text())
    ref = rec["metrics"]["detectors"]["cnn"]["completeness_vs_snr"]
    if not train_widths_only:
        diff = max(abs(ref[c][str(s)] - out["cnn"]["completeness"][c][str(s)]) for c in pools for s in SNR_POINTS)
        out["_reproduces_release_cnn_completeness_maxdiff"] = diff
    out["mcnemar_cnn_vs"] = {k: mcnemar(det_pos["cnn"], det_pos[k]) for k in kinds if k != "cnn"}
    out["n_test_pos"] = int(len(Xte_pos))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(P.DATA_DIR))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 7])
    ap.add_argument("--train-widths-only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    P.DATA_DIR = Path(a.data_dir).resolve()
    meta, flux, error = P.load_arrays()
    VEL = np.load(P.DATA_DIR / "mals_dr3_spectra.npz")["velocity"]
    dev = torch.device(a.device)
    results = {str(s): run_seed(s, meta, flux, error, VEL, dev, a.train_widths_only) for s in a.seeds}

    print("\nseed  detector              thr    recall [95% CI]        FAR/spec  artef.rej  narrow S/N3  S/N4  S/N5")
    for s, r in results.items():
        for k, v in r.items():
            if not isinstance(v, dict) or "recall" not in v:
                continue
            lo, hi = v["recall_wilson95"]
            n = v["completeness"]["narrow"]
            print(f"{s:>4}  {k:<20} {v['val_threshold']:6.2f}  {v['recall']:.3f} [{lo:.3f},{hi:.3f}]   "
                  f"{v['FAR_per_spectrum']:.4f}    {v['artefact_rejection']:.3f}      "
                  f"{n['3']:.3f}     {n['4']:.3f} {n['5']:.3f}")
        print(f"      McNemar CNN vs: " + ", ".join(f"{k} p={m['p_value']:.2g} ({m['cnn_only']}/{m['baseline_only']})"
                                              for k, m in r["mcnemar_cnn_vs"].items()))
        o = r["mf"].get("val_outliers", {})
        print(f"      MF val outliers: n={o.get('n')}, edge frac={o.get('frac_in_edge_15ch')}, "
              f"|v|<50 km/s frac={o.get('frac_within_50kms_of_v0')}")
        if "_reproduces_release_cnn_completeness_maxdiff" in r:
            print(f"      reproduces released CNN completeness: max |diff| = "
                  f"{r['_reproduces_release_cnn_completeness_maxdiff']:.4f}")
    tag = "_trainwidths" if a.train_widths_only else ""
    Path(P.BASE / f"validity_checks{tag}.json").write_text(json.dumps(results, indent=2))
    print(f"\nWrote validity_checks{tag}.json")


if __name__ == "__main__":
    main()
