#!/usr/bin/env python
"""
Follow-up to validity_checks.py: diagnose the pointing-wide v~0 dips that set the
classical detectors' 1% thresholds, and re-run the CNN-vs-classical comparison with
that velocity window removed. Uses the released CNN weights; nothing is retrained.

A. ABSORPTION OR ARTEFACT?  For each validation pointing with >= MIN_GROUP outlier
   dips, take the common dip channel and, over ALL clean field spectra in that
   pointing, rank-correlate the dip depth (Jy, from csubflux) with the source's
   continuum flux (gal_Peak_flux; units do not matter for a rank test).
     - real absorption:  depth ~ S_c (1 - e^-tau)  -> strong positive correlation
     - emission/imaging artefact (additive Jy/beam) -> no correlation
   Also reports the CNN score of each outlier vs the CNN threshold.

B. MASKED COMPARISON.  Zero the channels with |v| < --window km/s in every spectrum,
   set every detector's threshold on the masked validation field spectra, and measure
   completeness for lines injected only at |v0| > window + 10 km/s. Includes a fixed
   robust matched filter (median/MAD over valid, non-zero channels only).
   NOTE: real-absorber recall is not reported here, because most Galactic absorption
   lies inside the masked window.
   CAVEATS: lines are injected after masking, so broad-line wings can fall on the zeroed
   channels (narrow lines, injected at |v0| > window + 10 km/s, are unaffected); and the
   CNN was not retrained on masked spectra.

Usage:
    python vzero_checks.py --data-dir mals_dr3_spectra --seeds 42 1 7 --window 20
Writes vzero_checks.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

import r2a_pipeline as P
from validity_checks import mf_scores, ns_scores, EDGE

SNR_POINTS = (2, 3, 4, 5, 6, 8, 10, 12)
MIN_GROUP = 3


def robust_norm_valid(X):
    """Median/MAD computed over valid (non-zero) channels only; zeros stay zero."""
    Y = X.copy()
    for i in range(len(X)):
        v = X[i] != 0
        if v.sum() < 20:
            continue
        med = np.median(X[i, v])
        mad = 1.4826 * np.median(np.abs(X[i, v] - med))
        if mad > 0:
            Y[i, v] = (X[i, v] - med) / mad
    return Y


def part_a(seed, meta, flux, VEL, model, device, cnn_thr, mf_thr, Xva, va_mask):
    s_mf, arg = mf_scores(Xva)
    s_cnn = P._score(model, Xva, device)
    top = np.where(s_mf > mf_thr)[0]
    sub = meta.loc[va_mask.values].reset_index(drop=True)
    vel = VEL[va_mask.values]
    flx = flux[va_mask.values]
    outliers = [{"source": sub.loc[i, "source_name"], "pointing": sub.loc[i, "pointing_name"],
                 "v_kms": round(float(vel[i, arg[i]]), 1), "mf_score": round(float(s_mf[i]), 2),
                 "cnn_score": round(float(s_cnn[i]), 3), "cnn_flags_it": bool(s_cnn[i] > cnn_thr)}
                for i in top]
    groups = {}
    for o, i in zip(outliers, top):
        groups.setdefault(o["pointing"], []).append(int(arg[i]))
    tests = []
    for pt, chans in groups.items():
        if len(chans) < MIN_GROUP:
            continue
        ch = int(np.median(chans))
        rows = np.where(sub["pointing_name"].to_numpy() == pt)[0]
        lo, hi = max(ch - 1, 0), min(ch + 2, flx.shape[1])
        depth = -np.nanmin(flx[rows, lo:hi], axis=1)          # Jy, positive = deeper dip
        sc = sub.loc[rows, "gal_Peak_flux"].to_numpy(dtype=float)
        ok = np.isfinite(depth) & np.isfinite(sc)
        rho, p = spearmanr(sc[ok], depth[ok]) if ok.sum() >= 5 else (np.nan, np.nan)
        tests.append({"pointing": pt, "n_outliers": len(chans), "n_field_spectra": int(ok.sum()),
                      "v_kms": round(float(np.median(vel[rows, ch])), 1),
                      "spearman_rho_depth_vs_continuum": float(rho), "p_value": float(p)})
    return {"outliers": outliers,
            "cnn_flags_fraction": float(np.mean([o["cnn_flags_it"] for o in outliers])) if outliers else None,
            "pointing_tests": tests}


def part_b(seed, Xva, Xte, vel_va, vel_te, widths, model, device, window):
    def mask(X, vel):
        Y = X.copy()
        Y[np.abs(vel) < window] = 0.0
        return Y
    Mva, Mte = mask(Xva, vel_va), mask(Xte, vel_te)
    rng = np.random.default_rng(seed + 101)
    pools = {"narrow": widths[widths < 15], "broad": widths[widths > 30]}
    inj = {}
    for cls, pool in pools.items():
        for s in SNR_POINTS:
            Xi = Mte.copy()
            for i in range(len(Xi)):
                v = vel_te[i]
                lo, hi = sorted((v[EDGE], v[len(v) - EDGE]))
                v0 = rng.uniform(lo, hi)
                while abs(v0) < window + 10:
                    v0 = rng.uniform(lo, hi)
                Xi[i] -= P.physical_profile(v, v0, float(rng.choice(pool)), s)
            inj[(cls, s)] = Xi
    dets = {"cnn": lambda X: P._score(model, X, device),
            "mf": lambda X: mf_scores(X)[0],
            "mf_robust_valid": lambda X: mf_scores(robust_norm_valid(X))[0],
            "nsigma": lambda X: ns_scores(X)[0]}
    out = {}
    for k, f in dets.items():
        thr = float(np.quantile(f(Mva), 0.99))
        out[k] = {"val_threshold": thr,
                  "test_FAR_per_spectrum": float(np.mean(f(Mte) > thr)),
                  "completeness": {c: {str(s): float(np.mean(f(inj[(c, s)]) > thr)) for s in SNR_POINTS}
                                   for c in pools}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(P.DATA_DIR))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 7])
    ap.add_argument("--window", type=float, default=20.0, help="mask |v| < window km/s in part B")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    P.DATA_DIR = Path(a.data_dir).resolve()
    meta, flux, error = P.load_arrays()
    VEL = np.load(P.DATA_DIR / "mals_dr3_spectra.npz")["velocity"]
    dev = torch.device(a.device)
    res = {}
    for seed in a.seeds:
        P.set_seed(seed)
        tr, va, te = P.pointing_split(meta, seed)
        prim = meta["is_group_primary"] == True  # noqa: E712
        clean = prim & (meta["gal_n_comp"] == 0)
        conf = prim & (meta["label"] == 1)
        va_mask, te_mask = clean & meta["pointing_name"].isin(va), clean & meta["pointing_name"].isin(te)
        Xva = P.preprocess_snr(flux[va_mask.values], error[va_mask.values])[0]
        Xte = P.preprocess_snr(flux[te_mask.values], error[te_mask.values])[0]
        widths = meta.loc[(conf & meta["pointing_name"].isin(tr)).values, "gal_delta_v"].dropna().to_numpy()
        model = P.HI_Absorber_1DCNN()
        model.load_state_dict(torch.load(P.RUNS_DIR / f"w2_physical_seed{seed}.pth", map_location=dev))
        model.to(dev)
        cnn_thr = float(np.quantile(P._score(model, Xva, dev), 0.99))
        mf_thr = float(np.quantile(mf_scores(Xva)[0], 0.99))
        res[str(seed)] = {
            "A_absorption_or_artefact": part_a(seed, meta, flux, VEL, model, dev, cnn_thr, mf_thr, Xva, va_mask),
            "B_masked_comparison": part_b(seed, Xva, Xte, VEL[va_mask.values], VEL[te_mask.values],
                                          widths, model, dev, a.window),
        }
        A, B = res[str(seed)]["A_absorption_or_artefact"], res[str(seed)]["B_masked_comparison"]
        print(f"\n=== seed {seed} ===")
        print(f"A: CNN flags {A['cnn_flags_fraction']} of the {len(A['outliers'])} MF-threshold outliers")
        for t in A["pointing_tests"]:
            print(f"   {t['pointing']:<28} v={t['v_kms']:>6} km/s  outliers={t['n_outliers']:>2}  "
                  f"N={t['n_field_spectra']:>3}  rho(depth,S_c)={t['spearman_rho_depth_vs_continuum']:+.2f}  "
                  f"p={t['p_value']:.2g}")
        print(f"B (|v|<{a.window:g} km/s masked): detector  thr   FAR   narrow S/N 3/4/5      broad S/N 2/3")
        for k, v in B.items():
            n, b = v["completeness"]["narrow"], v["completeness"]["broad"]
            print(f"   {k:<16} {v['val_threshold']:5.2f}  {v['test_FAR_per_spectrum']:.4f}  "
                  f"{n['3']:.3f} {n['4']:.3f} {n['5']:.3f}     {b['2']:.3f} {b['3']:.3f}")
    Path(P.BASE / "vzero_checks.json").write_text(json.dumps(res, indent=2, default=str))
    print("\nWrote vzero_checks.json")


if __name__ == "__main__":
    main()
