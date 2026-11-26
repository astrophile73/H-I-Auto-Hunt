"""
R2 — Fetch MALS DR3 1-D HI 21-cm spectra (LSPW_10, Galactic window) for all GALHICAT sightlines.

Why this exists
---------------
The earlier "bulk images" route (r2_data_extraction.py / batched_csvs) returns 2-D continuum
cutouts (90x90 px, CASA .image.tt0) — no frequency axis, useless for a 1D-CNN. The MALS
public search API serves the actual extracted spectra (Gupta et al. 2025, A&A 698, A120):

    GET /mals/api/search/malsdr3v1/sources?ra=..&dec=..&radius=<arcsec>&spw=LSPW_10   -> source ids
    GET /mals/api/search/malsdr3v1/<source_id>/plot                                 -> spectrum
        {"spw": "SPW_10", "data": [{"Velocity(km/s)", "csubflux(Jy/b)", "error(Jy/b)"}, ...]}
        182 channels, ~5.5 km/s, -500..+500 km/s (LSRK), continuum-subtracted.

Pipeline
--------
  1. Cone-search each of the 391 pointing centres (radius 3600") -> source ids  [cache: raw/cones/]
  2. GET /plot per source                                                         [cache: raw/spectra/]
  3. Cross-match to MALS_GALHICAT_REL01.csv on the extraction pixel (pointing + Peak_pos) -> labels
  4. Crop to 180 native channels centred on v=0 (native grids are 181/182 channels)
     and consolidate -> mals_dr3_spectra.npz + mals_dr3_spectra_meta.csv
     (optional --fits: one FITS binary table per sightline in fits_spectra/)

Resumable: every response is cached on disk; re-running skips what already exists.
Polite: single connection, DELAY seconds between requests, exponential back-off on errors.

Usage
-----
    python r2_fetch_spectra.py --pilot J215131.44+070927.1   # one pointing, sanity check
    python r2_fetch_spectra.py                               # everything (~19.3k spectra, a few hours)
    python r2_fetch_spectra.py --consolidate-only --fits     # rebuild outputs from cache
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord
import astropy.units as u

# --- CONFIGURATION ---
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:  # pasted into a Jupyter cell: use the notebook's working directory (R2/)
    BASE_DIR = os.getcwd()
API = "https://mals.iucaa.in/mals/api/search/malsdr3v1"
GALHICAT_CSV = os.path.join(BASE_DIR, "MALS_GALHICAT_REL01.csv")
OUT_DIR = os.path.join(BASE_DIR, "mals_dr3_spectra")
CONE_DIR = os.path.join(OUT_DIR, "raw", "cones")
SPEC_DIR = os.path.join(OUT_DIR, "raw", "spectra")
FITS_DIR = os.path.join(OUT_DIR, "fits_spectra")
CONE_RADIUS_ARCSEC = 3600   # primary-beam sources lie within ~49' of the pointing centre
SPW = "LSPW_10"             # only SPW with released HI 21-cm spectra in DR3
DELAY = 0.4                 # seconds between requests
PEAKPOS_KEY = "spec_cnt_peakposf_sm_formatted"  # pixel the spectrum was extracted at == GALHICAT Peak_pos
# Native grids are 181 or 182 channels (per-pointing LSRK correction shifts the grid by < 1 channel).
# Crop every spectrum to N_CHAN native channels centred on v = 0 — no interpolation, so the
# radiometer noise stays independent channel-to-channel (resampling would correlate it).
N_CHAN = 180

session = requests.Session()
session.headers["User-Agent"] = "R2-HI-absorption-research/1.0 (python-requests)"


def get_json(url, params=None, retries=5):
    """GET with exponential back-off; returns parsed JSON or None."""
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=60)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("application/json"):
                return r.json()
            if r.status_code == 200:
                return json.loads(r.text)
            print(f"   HTTP {r.status_code} for {r.url}")
        except (requests.RequestException, ValueError) as e:
            print(f"   {type(e).__name__}: {e}")
        time.sleep(DELAY * 2 ** (attempt + 2))
    return None


def pointing_centre(p_name):
    """J215131.44+070927.1 -> SkyCoord (same decoding as r2_data_extraction.ipynb)."""
    ra = f"{p_name[1:3]}h{p_name[3:5]}m{p_name[5:10]}s"
    dec = f"{p_name[10:13]}d{p_name[13:15]}m{p_name[15:]}s"
    return SkyCoord(ra, dec, frame="icrs")


def fetch_cone(p_name):
    path = os.path.join(CONE_DIR, f"{p_name}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        if all(PEAKPOS_KEY in s for s in rows):
            return rows
        # cache written by the first version (subset of fields) -> refetch
    c = pointing_centre(p_name)
    d = get_json(f"{API}/sources", params={"ra": f"{c.ra.deg:.6f}", "dec": f"{c.dec.deg:.6f}",
                                           "radius": CONE_RADIUS_ARCSEC, "spw": SPW})
    time.sleep(DELAY)
    if d is None or d.get("result_type") != "catalogue":
        print(f"   Unexpected cone result for {p_name}: {None if d is None else d.get('result_type')}")
        return None
    # keep only sources belonging to this pointing (cones of neighbouring pointings can overlap)
    rows = [s for s in d["catalogue"] if s.get("pointing_name") == p_name]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    return rows


def fetch_spectrum(source_id):
    path = os.path.join(SPEC_DIR, f"{source_id}.json")
    if os.path.exists(path):
        return True
    d = get_json(f"{API}/{source_id}/plot")
    time.sleep(DELAY)
    if not d or not d.get("data"):
        return False
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f)
    return True


def name_to_coord(names):
    """'MALS J215131.45+070926.7' or 'J215131.44+070926.7' -> SkyCoord (position encoded in the name)."""
    n = pd.Series(names).str.replace("MALS ", "", regex=False).str.replace("J", "", n=1)
    return SkyCoord(n.str[:9].str.replace(r"(\d\d)(\d\d)(.+)", r"\1h\2m\3s", regex=True).values,
                    n.str[9:].str.replace(r"([+-]\d\d)(\d\d)(.+)", r"\1d\2m\3s", regex=True).values)


def crop_to_common_grid(data):
    """Native 181/182-channel spectrum -> N_CHAN native channels centred on the channel nearest v = 0."""
    v = np.array([r["Velocity(km/s)"] for r in data])
    i0 = int(np.argmin(np.abs(v))) - N_CHAN // 2
    if i0 < 0 or i0 + N_CHAN > len(v):
        return None
    sl = slice(i0, i0 + N_CHAN)
    return (v[sl], np.array([r["csubflux(Jy/b)"] for r in data])[sl],
            np.array([r["error(Jy/b)"] for r in data])[sl])


def consolidate(write_fits=False):
    """Cache -> spectra array + metadata table cross-matched to GALHICAT labels."""
    rows = []
    for fn in sorted(os.listdir(CONE_DIR)):
        with open(os.path.join(CONE_DIR, fn), encoding="utf-8") as f:
            rows.extend(json.load(f))
    api_cols = ["id", "source_name", "pointing_name", "ra_mean", "dec_mean", "ra_max", "dec_max",
                "peak_flux", "total_flux", "distance_pointing", "s_code", "spec_cnt_peakflux_sm", PEAKPOS_KEY]
    src = pd.DataFrame(rows).reindex(columns=api_cols).drop_duplicates("id")
    src = src[src["id"].apply(lambda i: os.path.exists(os.path.join(SPEC_DIR, f"{i}.json")))]

    vel, flux, err, keep, n_native = [], [], [], [], {}
    for sid in src["id"]:
        with open(os.path.join(SPEC_DIR, f"{sid}.json"), encoding="utf-8") as f:
            data = json.load(f)["data"]
        n_native[len(data)] = n_native.get(len(data), 0) + 1
        cropped = crop_to_common_grid(data)
        if cropped is None:
            continue
        vel.append(cropped[0]); flux.append(cropped[1]); err.append(cropped[2]); keep.append(sid)
    print(f"Native channel counts: {n_native} -> kept {len(keep)} cropped to {N_CHAN} channels")
    src = src.set_index("id").loc[keep].reset_index()
    vel, flux, err = (np.asarray(a, dtype=np.float32) for a in (vel, flux, err))

    # --- cross-match with GALHICAT on the extraction pixel (pointing + Peak_pos, exact string) ---
    # Several catalogue sources can share one peak pixel (components of one island) and therefore one
    # spectrum; pair them greedily by the separation of the positions encoded in their names.
    g = pd.read_csv(GALHICAT_CSV, low_memory=False).drop(columns=["Unnamed: 0"], errors="ignore")
    g = g.assign(g_idx=np.arange(len(g)))
    s = src.reset_index(drop=True).assign(s_idx=np.arange(len(src)))
    pairs = s[["s_idx", "pointing_name", PEAKPOS_KEY, "source_name"]].merge(
        g[["g_idx", "Pointing_id", "Peak_pos", "Source_name"]],
        left_on=["pointing_name", PEAKPOS_KEY], right_on=["Pointing_id", "Peak_pos"])
    pairs["name_sep"] = name_to_coord(pairs["source_name"]).separation(name_to_coord(pairs["Source_name"])).arcsec
    used_s, used_g, best = set(), set(), {}
    for r in pairs.sort_values("name_sep").itertuples():
        if r.s_idx not in used_s and r.g_idx not in used_g:
            best[r.s_idx] = (r.g_idx, r.name_sep)
            used_s.add(r.s_idx); used_g.add(r.g_idx)

    label_cols = ["Source_name", "Pointing_id", "Peak_pos", "Peak_flux", "Spec_rms", "Peak_pos_l", "Peak_pos_b",
                  "Vis_flag", "n_clump", "n_comp", "tau_max_val", "pos_max", "tau_int_val", "delta_v"]
    lab = pd.DataFrame(np.nan, index=s.index, columns=label_cols, dtype=object)
    for si, (gi, _) in best.items():
        lab.loc[si] = g.iloc[gi][label_cols].values
    meta = pd.concat([s.drop(columns="s_idx"), lab.add_prefix("gal_")], axis=1)
    meta["match_name_sep_arcsec"] = pd.Series({si: v[1] for si, v in best.items()})
    matched = meta["gal_Source_name"].notna()
    # label: 1 = confirmed absorber, 0 = no detection, -1 = rejected candidate (hard negative / artefact)
    meta["label"] = np.where(meta["gal_Vis_flag"] == True, 1,
                             np.where(meta["gal_Vis_flag"] == False, -1, 0))
    meta.loc[~matched, "label"] = -99   # unmatched — exclude until checked
    # sightlines sharing an extraction pixel carry the SAME spectrum: dedupe on spec_group before
    # counting or training, and never let one group straddle train/val/test
    meta["spec_group"] = meta["pointing_name"] + "|" + meta[PEAKPOS_KEY].astype(str)
    meta["is_group_primary"] = ~meta.duplicated("spec_group")

    np.savez_compressed(os.path.join(OUT_DIR, "mals_dr3_spectra.npz"),
                        source_id=meta["id"].values, velocity=vel, flux=flux, error=err)
    meta.to_csv(os.path.join(OUT_DIR, "mals_dr3_spectra_meta.csv"), index=False)
    print(f"Consolidated {len(meta)} spectra ({meta['is_group_primary'].sum()} unique extraction pixels) | "
          f"matched to GALHICAT: {matched.sum()} | labels: {meta['label'].value_counts().to_dict()}")

    if write_fits:
        from astropy.io import fits
        os.makedirs(FITS_DIR, exist_ok=True)
        for i, row in meta.iterrows():
            out = os.path.join(FITS_DIR, f"{row['id']}_{row['source_name'].replace(' ', '_')}_LSPW10.fits")
            cols = [fits.Column("VELOCITY", "E", "km/s", array=vel[i]),
                    fits.Column("FLUX", "E", "Jy/beam", array=flux[i]),
                    fits.Column("ERROR", "E", "Jy/beam", array=err[i])]
            hdu = fits.BinTableHDU.from_columns(cols)
            for k, v in (("SRCID", row["id"]), ("SRCNAME", row["source_name"]),
                         ("POINTING", row["pointing_name"]), ("RA", float(row["ra_mean"])),
                         ("DEC", float(row["dec_mean"])), ("LABEL", int(row["label"])),
                         ("SPECSYS", "LSRK"), ("ORIGIN", "MALS DR3 public API")):
                hdu.header[k] = v
            hdu.writeto(out, overwrite=True)   # always rewrite: labels/grid may change between versions
        print(f"FITS spectra written to {FITS_DIR}")
    return meta


def run(pilot=None, fits=False, consolidate_only=False):
    """Notebook entry point, e.g. run(pilot="J215131.44+070927.1") or run(fits=True)."""
    for d in (CONE_DIR, SPEC_DIR):
        os.makedirs(d, exist_ok=True)

    if not consolidate_only:
        pointings = sorted(pd.read_csv(GALHICAT_CSV, usecols=["Pointing_id"])["Pointing_id"].dropna().unique())
        if pilot:
            pointings = [pilot]
        print(f"{len(pointings)} pointing(s) to process.")
        n_ok = n_fail = 0
        for k, p in enumerate(pointings, 1):
            rows = fetch_cone(p)
            if rows is None:
                continue
            for s in rows:
                if fetch_spectrum(s["id"]):
                    n_ok += 1
                else:
                    n_fail += 1
            print(f"[{k}/{len(pointings)}] {p}: {len(rows)} sources | total ok={n_ok} failed={n_fail}")
    return consolidate(write_fits=fits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", help="process a single pointing name only")
    ap.add_argument("--fits", action="store_true", help="also write one FITS table per sightline")
    ap.add_argument("--consolidate-only", action="store_true")
    args = ap.parse_args()
    run(pilot=args.pilot, fits=args.fits, consolidate_only=args.consolidate_only)


if __name__ == "__main__":
    main()
