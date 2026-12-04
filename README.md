# H-I-Auto-Hunt

An injection-trained 1D convolutional network for detecting Galactic H I 21-cm absorption in MeerKAT MALS DR3 spectra, evaluated without train–test leakage against two classical detectors: a matched filter and a single-channel N-sigma cut.

> **Version 1.0.0 is archived on Zenodo: [doi:10.5281/zenodo.24833622](https://doi.org/10.5281/zenodo.24833622).** The citable versions of this work are deposited on Zenodo, and this repository is the live backup of that deposit. [CHANGELOG.md](CHANGELOG.md) lists every version, its DOI and its significance.

## Result

The test sets are MALS pointings that the model never saw. The detection threshold is fixed on separate validation pointings so that 1% of noise-only spectra are flagged. Numbers are the mean ± spread over three independent pointing splits.

| On real spectra | CNN | Matched filter | N-sigma |
|---|---|---|---|
| Recall on GALHICAT-confirmed absorbers | **0.70 ± 0.02** | 0.63 ± 0.02 | 0.57 ± 0.02 |
| False alarms per MHz (held-out field spectra) | 0.0009 | 0.0010 | 0.0010 |
| Rejection of visually rejected candidates (artefacts) | 0.74 ± 0.09 | 0.96 ± 0.02 | **1.00** |
| PR-AUC, absorbers vs. field noise | 0.936 | **0.969** | 0.953 |

Completeness of injected lines, by the line's peak per-channel S/N:

| Peak S/N | 3 | 4 | 5 | 6 |
|---|---|---|---|---|
| Narrow lines (FWHM < 15 km/s): CNN | **0.23** | **0.60** | **0.83** | 0.93 |
| Narrow lines: matched filter | 0.04 | 0.25 | 0.66 | 0.91 |
| Broad lines (FWHM > 30 km/s): CNN | 0.96 | 1.00 | 1.00 | 1.00 |
| Broad lines: matched filter | 0.93 | 1.00 | 1.00 | 1.00 |

**Reading.** The CNN improves completeness for weak, narrow lines, the scale of the cold neutral medium. At a fixed false-alarm rate it recovers more of the real confirmed absorbers. The matched filter does as well or better on broad and bright lines, ranks absorbers slightly better overall, and is much better at rejecting the artefacts that human inspectors flagged.

![Completeness of injected lines against their peak S/N, for narrow and broad lines: CNN, matched filter and N-sigma cut](figures/fig_completeness.png)

*Completeness of synthetic lines injected into held-out noise spectra. Lines are the mean over three pointing splits, bands their full range. The plotted values are in [figures/fig_completeness.csv](figures/fig_completeness.csv).*

A 1D Grad-CAM on the highest-scoring real test absorber peaks within one channel (5.5 km/s) of the absorption dip ([figure](r2a_runs/gradcam_w2_physical_seed42.png)).

## Scope

- **Galactic window only.** The released DR3 spectra (`LSPW_10`) cover −500 to +500 km/s around the 21-cm line at z ≈ 0. This work does not detect intervening absorbers and does not measure Ω_HI. Both need UHF or wide-band data such as ASKAP FLASH.
- **A methods result.** It reports what an injection-trained CNN adds over classical detectors, and what it costs. It is not a discovery claim.

## Data

The spectra come from the MeerKAT Absorption Line Survey Data Release 3 (`malsdr3v1`; Gupta et al. 2025, A&A 698, A120). The labels come from the MALS Galactic H I absorption catalogue `MALS_GALHICAT_REL01.csv`.

The data are not redistributed here. `r2_fetch_spectra.py` rebuilds them from the public MALS API. [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) gives the sources, retrieval dates, counts and SHA-256 checksums, so a rebuilt copy can be checked against the one used here.

## Method

1. **Spectra.** 18,948 continuum-subtracted spectra from 390 pointings. Each is cropped to 180 native channels of 5.51 km/s; spectra are never resampled.
2. **Input.** Each channel is expressed as per-channel S/N = flux / error. Absorption is a negative dip.
3. **Training.** Only synthetic positives are used: 1–3 Gaussian components, integrated over each channel. Widths are drawn from the confirmed-absorber widths in GALHICAT, positions span the whole band, and peak S/N is 3–15. They are injected into GALHICAT sightlines with no fitted components (`n_comp == 0`) from the training pointings. No real absorber is used in training.
4. **Model.** A dilated residual 1D CNN (dilations 1, 2, 4; 32 channels; global max-pooling), trained with focal loss.
5. **Evaluation.**
   - The 390 pointings are split 70/15/15 by pointing, so spectra from one observation never span splits.
   - The threshold is set on the validation pointings.
   - On the test pointings we measure recall on confirmed absorbers, the false-alarm rate on held-out field spectra, artefact rejection, and injection–recovery completeness.
   - The matched filter and the N-sigma cut receive the same inputs and the same injected realisations.

The full write-up is in [docs/REPORT.md](docs/REPORT.md).

## Reproduce

```bash
pip install -r requirements.txt

# Stage 1 - data. Put MALS_GALHICAT_REL01.csv (from https://mals.iucaa.in) in this folder.
python r2_fetch_spectra.py --pilot J215131.44+070927.1   # optional single-pointing check
python r2_fetch_spectra.py                               # all pointings: a few hours, rate-limited, resumable

# Stage 2 - the reported results (one run per pointing split)
python r2a_pipeline.py --seed 42 --split pointing --inject physical --gradcam
python r2a_pipeline.py --seed 1  --split pointing --inject physical
python r2a_pipeline.py --seed 7  --split pointing --inject physical

# Completeness figure (reads only the stored run records; no data or GPU needed)
python make_figures.py
```

- If the data live elsewhere, pass `--data-dir PATH`.
- Each run writes a JSON record (configuration, library versions, metrics) and the model weights to `r2a_runs/`.
- With the same seed, software and hardware, the metrics are bit-identical. A different GPU, a CPU run, or other library versions can change the last digits.
- A GPU is optional.

## Repository layout

```
r2_fetch_spectra.py        Stage 1: fetch, label and consolidate the MALS DR3 LSPW_10 spectra
r2_build_spectra_urls.py   optional: table of pointing / source / position / spectrum URL
r2a_pipeline.py            Stage 2: training, evaluation, baselines, completeness, Grad-CAM
r2a_runs/                  run records (JSON), model weights, Grad-CAM figure
make_figures.py            the completeness figure, rebuilt from the run records
figures/                   the completeness figure (PDF, PNG) and its plotted values (CSV)
docs/REPORT.md             full report
docs/DATA_PROVENANCE.md    data sources, counts, checksums
docs/RELEASING.md          how versions are deposited on Zenodo
CHANGELOG.md               versions and their significance
CITATION.cff               citation metadata
```

What is in `r2a_runs/`:

| Files | What they are |
|---|---|
| `w2_physical_seed{42,1,7}.*` | **The reported results** |
| `w3_pointing_snr_seed{42,1,7}.*` | Same evaluation, with the earlier simplified injection (a single fixed-width Gaussian placed near the band centre, plus sub-channel spikes in training). Superseded; kept for the record. |
| `w1_snr_seed42.*`, `regress_tau_seed42.*` | References for the method's development steps. Evaluated with a random split and a test-set threshold, so they are **not** results. |

## Limitations

- **Injected line amplitude** is set by peak S/N, not by optical depth × continuum S/N. Completeness is therefore expressed in detector units.
- **Small artefact set.** Each test split has only 66–92 artefact candidates, so the artefact-rejection figures are noisy.
- **Limited exploration.** One architecture, no hyperparameter search, three pointing splits.
- **Unresolved narrow lines.** 5.5 km/s channels do not resolve the narrowest cold-gas lines.
- **Faint absorption in negatives.** Some `n_comp == 0` sightlines may contain absorption too faint for GALHICAT to have fitted.
- **Classifier granularity.** The classifier decides per spectrum. The rate per MHz is the per-spectrum rate divided by the 4.68 MHz bandwidth of a spectrum.
- **Missing sightlines.** 326 GALHICAT sightlines (36 of them confirmed absorbers) are not served by the public API (see the provenance file).

## Versions

- Zenodo holds the citable versions; this repository mirrors them.
- Each Zenodo version has a matching git tag, and [CHANGELOG.md](CHANGELOG.md) records its DOI and significance:
  - **major:** reported numbers or claims change;
  - **minor:** new analysis added;
  - **patch:** fixes that do not change any output.
- The first prototype is preserved at the git tag [`v0.1-legacy`](https://github.com/astrophile73/H-I-Auto-Hunt/tree/v0.1-legacy). It is superseded because its headline results do not reproduce (reasons in the changelog).

## Citation and credit

## Citation and credit

If you use this work, please cite the archived version on Zenodo:

> Kondekar, R. (2026). *H-I-Auto-Hunt: an injection-trained 1D CNN for Galactic H I 21 cm absorption in MeerKAT MALS DR3* (Version 1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.24833622

GitHub's "Cite this repository" button gives the same reference from [CITATION.cff](CITATION.cff). Later versions get their own DOIs, listed in the [changelog](CHANGELOG.md).

Please also cite the MALS data: Gupta, N., et al. 2025, *A&A*, 698, A120 ([doi:10.1051/0004-6361/202452407](https://doi.org/10.1051/0004-6361/202452407)), and acknowledge the MeerKAT telescope, operated by the South African Radio Astronomy Observatory (SARAO).

## Licence

The code is released under the [MIT License](LICENSE). The MALS data products remain subject to the MALS data-release terms.

## Use of AI assistance

Claude Code (Anthropic) was used as a coding and writing assistant during this work. I reviewed all code, results and text.
