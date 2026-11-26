# Data provenance

The spectra and labels used in this work come from public MeerKAT Absorption Line Survey (MALS) products. They are **not redistributed** in this repository. This file records where they came from, when, and how to check that a rebuilt copy is identical to the one behind the reported results.

## Sources

| Product | Origin | Reference |
|---|---|---|
| 1D spectra, `LSPW_10` (Galactic 21-cm window) | MALS DR3 public search API, `https://mals.iucaa.in/mals/api/search/malsdr3v1` | Gupta et al. 2025, A&A 698, A120 (arXiv:2504.00097) |
| Labels: `MALS_GALHICAT_REL01.csv` | MALS Galactic H I absorption catalogue, release 01, from the MALS portal `https://mals.iucaa.in` | Gupta et al. 2025 |

API calls made by `r2_fetch_spectra.py`:

```
GET /sources?ra=<deg>&dec=<deg>&radius=3600&spw=LSPW_10    -> sources in each pointing (cone search on the pointing centre)
GET /<source_id>/plot                                      -> spectrum: Velocity(km/s), csubflux(Jy/b), error(Jy/b)
```

The fetcher waits 0.4 s between requests, backs off on errors, and caches every response, so a rerun only fetches what is missing.

## Retrieval

| Item | Date |
|---|---|
| `MALS_GALHICAT_REL01.csv` downloaded | 2026-09-28 |
| Spectra fetched and consolidated (`mals_dr3_spectra.npz`, `_meta.csv`) | 2026-10-09 |

## Counts

| | N |
|---|---|
| GALHICAT rows | 19,274 |
| Pointings cone-searched and cached | 390 |
| Spectra cached and consolidated | 18,948 |
| Native grid: 181 channels / 182 channels | 11,383 / 7,565 |
| After cropping to 180 native channels centred on v = 0 (no interpolation) | 18,948 |
| Matched to GALHICAT on extraction pixel (`spec_cnt_peakposf_sm_formatted` = `Peak_pos`, same pointing) | 18,948 (100%) |
| Unique extraction pixels (`is_group_primary`) | 18,521 |
| Labels, all rows: no detection / confirmed / rejected candidate | 15,303 / 3,122 / 523 |
| Primaries with `gal_n_comp == 0` (clean field negatives used here) | 15,037 |
| Primaries with `Vis_flag == True` (confirmed absorbers) | 3,016 |
| Primaries with `Vis_flag == False` (artefacts) | 511 |

**Sightlines the API does not serve.** 326 GALHICAT rows, 36 of them confirmed absorbers, are absent from the API:
- J124448.99−044610.2: 91 sources missing.
- J054518.09−261857.3: 44 sources missing.
- J230036.41+194002.9: 44 sources missing; its cone search returns HTTP 404.
- About 147 more are scattered across other pointings.

These sightlines are excluded.

**Shared spectra.** Some GALHICAT rows share an extraction pixel and therefore an identical spectrum. `spec_group` groups them and `is_group_primary` marks one per group. Only primaries are used. No group spans two pointings, so splitting by pointing keeps each group within one split.

## Checksums (SHA-256)

| File | Bytes | SHA-256 |
|---|---|---|
| `mals_dr3_spectra/mals_dr3_spectra.npz` | 13,194,652 | `207ac1757e231abc10d033daf955f301039cffd8952f2e772d7b8a4fc2a4a113` |
| `mals_dr3_spectra/mals_dr3_spectra_meta.csv` | 8,750,411 | `51a8684b425918340ef0d2ad147b755598c141254a17191328090fc1f52ce846` |
| `MALS_GALHICAT_REL01.csv` | 8,724,335 | `125e3075963bfd36d449251e93bf30320f005ee3b44919f792b4aa84397f0a1f` |

The `.npz` file holds `source_id`, `velocity`, `flux` and `error` arrays (18,948 × 180, float32).

Server-side changes to the MALS products could make a rebuilt copy differ. If your checksums do not match, the reported numbers may not reproduce exactly. Please note the difference when you report results.

## Metadata columns used by `r2a_pipeline.py`

| Column | Meaning |
|---|---|
| `pointing_name` | MALS pointing. This is the unit of the train/validation/test split |
| `label` | 1 = `Vis_flag` True (confirmed), −1 = `Vis_flag` False (rejected candidate), 0 = otherwise |
| `gal_n_comp` | Number of GALHICAT fitted components. Clean negatives require 0 |
| `is_group_primary`, `spec_group` | Deduplication of shared spectra |
| `gal_delta_v` | GALHICAT line width (km/s) of confirmed absorbers. Used as the prior for injected line widths |
| `source_name` | MALS source name |

## Terms

MALS data products remain subject to the MALS data-release terms. Please cite Gupta et al. (2025) and acknowledge the MeerKAT telescope, operated by SARAO.
