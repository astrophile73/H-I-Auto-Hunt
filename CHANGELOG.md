# Changelog

Every citable version of this work is a version of the Zenodo deposit. This repository carries a git tag of the same name. Each entry records the version's Zenodo DOI, once deposited, and its significance:

- **Major:** reported numbers or claims change.
- **Minor:** new analysis or outputs are added; previously reported numbers are unchanged.
- **Patch:** documentation or code fixes that change no output.

Concept DOI (always resolves to the latest version): [10.5281/zenodo.24833621](https://doi.org/10.5281/zenodo.24833621)

## [2.0.0]: 2026-12-09, validity checks; corrected interpretation

Zenodo version DOI: [10.5281/zenodo.25010021](https://doi.org/10.5281/zenodo.25010021)

Significance: **Major.** Every reported number is unchanged, but one claim changes. Version 1.0.0 said the CNN improves completeness for weak, narrow lines. That gap comes from the classical detectors' thresholds, which are raised by dips near zero velocity in the reference spectra. Away from zero velocity, the matched filter is at least as complete.

### Added
- `validity_checks.py`, with results in `validity_checks.json`:
  - a paired McNemar test of CNN against the classical detectors on real absorbers (CNN vs matched filter p ≤ 2×10⁻⁴ in each split) and Wilson intervals;
  - the location of the validation outliers that set each threshold (all within 50 km/s of zero velocity, none at the band edges);
  - variants of the classical detectors with edge exclusion and with robust normalisation.
- `vzero_checks.py`, with results in `vzero_checks.json`:
  - a per-pointing test of dip depth against continuum flux (four of eight pointings consistent with uncatalogued absorption, four with imaging residuals);
  - the comparison with |v| < 20 km/s excluded (matched filter at least as complete as the CNN).

### Changed
- README ("Reading", new "Validity checks" section, limitations) and `docs/REPORT.md` (abstract, new section 5.5, discussion, limitations, conclusion): the CNN's advantage is now described as robustness to contamination of the reference spectra near zero velocity, not greater sensitivity to weak lines.

## [1.0.0]: 2026-12-04, reproducible pipeline with leakage-free evaluation

Zenodo version DOI: [10.5281/zenodo.24833622](https://doi.org/10.5281/zenodo.24833622)

Significance: **Major.** It replaces the v0.1 prototype and all of its results.

### Changed
- **Pipeline.** `r2a_pipeline.py` replaces `main.ipynb`. Every random number generator is seeded, kernels are deterministic, and each run writes a JSON record of its configuration, library versions and metrics.
- **Data.** 18,948 native 180-channel spectra from the MALS DR3 search API (`r2_fetch_spectra.py`). They replace 1,072 spectra that had been resampled to 1,024 channels.
- **Labels.** Each spectrum is matched to GALHICAT on its extraction pixel. Clean negatives must have `gal_n_comp == 0`.
- **Input.** Per-channel S/N (flux / error).
- **Training set.** Synthetic lines only: Gaussians integrated over each channel, widths from GALHICAT, positions across the band. They are injected into clean spectra from the training pointings.
- **Evaluation.**
  - The pointings are split 70/15/15 by pointing, and three such splits are run.
  - The threshold is set on validation data.
  - The false-alarm rate is measured on held-out field spectra.
  - Completeness is measured for narrow and broad lines separately.
- **Baselines.** A matched-filter bank and a single-channel N-sigma cut run on the same inputs.
- **Explainability.** 1D Grad-CAM on a real absorber in the test set.

### Added
- `make_figures.py`: the completeness figure (the fraction of injected lines recovered against their peak S/N, for narrow and broad lines, comparing the CNN, the matched filter and the N-sigma cut), rebuilt from the run records alone. The plotted values are written to `figures/fig_completeness.csv`.

### Removed
- The "blind discovery", Ω_HI and "zero false-alarm rate" claims.
- The v0.1 prototype files. They remain available at tag `v0.1-legacy`.

### Results
See the tables in [README.md](README.md). The run records are `r2a_runs/w2_physical_seed{42,1,7}.json`.

## [v0.1-legacy]: 2026-10-18 (git tag only; never deposited on Zenodo)

First end-to-end prototype. **Superseded.** Its headline results do not reproduce, for these reasons:
- no random seed was set;
- the "clean" training spectra included real GALHICAT absorbers labelled as negatives;
- the blind scan ran over the same spectra used for training;
- the false-alarm-rate cell hard-coded zero false positives;
- the kinematic fit was hard-coded to a single source;
- Ω_HI was computed from Galactic gas with an assumed continuum flux and an assumed path length.
