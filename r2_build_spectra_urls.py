"""
R2 — Build the LSPW_10 linkage table: pointing <-> source name <-> RA/Dec <-> spectrum URL.

Why this exists
---------------
The website's "Plot Data" download is a browser-side blob: URL (made from JSON the page already
fetched), so it cannot be reused. The JSON itself comes from

    GET /mals/api/search/malsdr3v1/<source_id>/plot

and <source_id> is the `source_id` column of catalogue_malsdr3v1_all.csv for the LSPW_10 rows
(verified 2026-10-09: e.g. MALS J214827.96+070959.5 -> 74768 -> 182-channel SPW_10 spectrum).
No cone search is needed to build the URLs.

Notes
-----
  * Each SPW has its own source catalogue: the LSPW_10 name of a source differs slightly from its
    LSPW_13 name (J214827.96+070959.5 vs J214828.00+070958.7). Always filter on spw_id == LSPW_10.
  * 44 names appear twice: the same sky source seen in two overlapping pointings. These are
    independent spectra with different source_id; the unique key is source_id
    (or pointing_name + source_name).
  * Labels: GALHICAT names do not match catalogue names (only 4,780/18,948 match on name+pointing).
    Join labels via the extraction pixel (Peak_pos) as in r2_fetch_spectra.py.

Usage
-----
    python r2_build_spectra_urls.py      # -> mals_lspw10_spectra_urls.csv (no network access)
"""
import os
import re

import pandas as pd

# --- CONFIGURATION ---
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:  # pasted into a Jupyter cell: use the notebook's working directory (R2/)
    BASE_DIR = os.getcwd()
API = "https://mals.iucaa.in/mals/api/search/malsdr3v1"
CATALOGUE_CSV = os.path.join(BASE_DIR, "catalogue_malsdr3v1_all.csv")
OUT_CSV = os.path.join(BASE_DIR, "mals_lspw10_spectra_urls.csv")
SPW = "LSPW_10"  # only SPW with released HI 21-cm spectra in DR3

NAME_RE = re.compile(r"J(\d{2})(\d{2})(\d{2}\.\d+)([+-])(\d{2})(\d{2})(\d{2}\.\d+)")


def name_to_sexagesimal(name):
    """'J214827.96+070959.5' -> ('21:48:27.96', '+07:09:59.5'), the format the website search box takes."""
    m = NAME_RE.search(name)
    if m is None:
        return None, None
    rh, rm, rs, sign, dd, dm, ds = m.groups()
    return f"{rh}:{rm}:{rs}", f"{sign}{dd}:{dm}:{ds}"


def build():
    cat = pd.read_csv(CATALOGUE_CSV, usecols=["source_id", "source_name", "pointing_name", "spw_id",
                                              "ra_max", "dec_max", "peak_flux"])
    t = cat[cat["spw_id"] == SPW].copy()
    t[["ra_hms", "dec_dms"]] = t["source_name"].apply(lambda n: pd.Series(name_to_sexagesimal(n)))
    t["plot_url"] = API + "/" + t["source_id"].astype(str) + "/plot"
    t = t.rename(columns={"ra_max": "ra_deg", "dec_max": "dec_deg", "peak_flux": "peak_flux_mJy"})
    t = t[["pointing_name", "source_name", "source_id", "ra_hms", "dec_dms", "ra_deg", "dec_deg",
           "peak_flux_mJy", "plot_url"]].sort_values(["pointing_name", "source_name"])

    assert t["source_id"].is_unique
    assert not t.duplicated(["pointing_name", "source_name"]).any()
    assert t["ra_hms"].notna().all()
    t.to_csv(OUT_CSV, index=False)
    print(f"{len(t)} LSPW_10 sources in {t['pointing_name'].nunique()} pointings -> {OUT_CSV}")
    return t


if __name__ == "__main__":
    build()
