# Detecting Galactic H I 21-cm absorption in MALS DR3 with an injection-trained 1D CNN

*Technical report accompanying the H-I-Auto-Hunt deposit. All numbers come from the run records in `r2a_runs/`.*

## Abstract

We train a dilated 1D convolutional network to detect H I 21-cm absorption in 18,948 continuum-subtracted MeerKAT MALS DR3 spectra of the Galactic 21-cm window. The training positives are synthetic only, so no real absorber is used in training.

The model is evaluated on MALS pointings it never saw. The detection threshold is set on separate validation pointings, and the false-alarm rate is measured on held-out field spectra. The CNN is compared with a matched-filter bank and a single-channel N-sigma detector on identical inputs. All results are averaged over three pointing splits, at a threshold that flags 1% of validation noise spectra.

- The CNN recovers **70 ± 2%** of GALHICAT-confirmed absorbers. The matched filter recovers 63 ± 2% and the N-sigma cut 57 ± 2%, at a false-alarm rate of about 0.001 per MHz.
- For weak, narrow lines (FWHM < 15 km/s) the CNN is clearly more complete: 0.23 vs 0.04 at peak S/N 3, and 0.60 vs 0.25 at peak S/N 4.
- The matched filter ranks absorbers slightly better overall (PR-AUC 0.969 vs 0.936).
- The matched filter rejects visually rejected candidates (artefacts) far better: 0.96 vs 0.74.

The CNN's advantage is therefore specific to weak lines at cold-neutral-medium scales. It is not a general improvement on classical detection.

## 1. Introduction

21-cm absorption against bright radio continuum sources traces cold neutral hydrogen, independently of how luminous the absorber is. SKA-precursor surveys produce more sightlines than people can inspect by eye. Their spectra also carry radio-frequency interference and bandpass structure that a simple threshold cannot handle.

Machine-learning detectors are a natural response, but a detection claim only holds up when four conditions are met:
- it is measured on real spectra;
- train and test data come from different observations;
- the false-alarm rate is actually measured;
- it is compared with the classical baseline it is meant to replace.

This report applies all four to MALS DR3.

## 2. Aim and objectives

**Aim:** a reproducible, interpretable detector for sparse, variable-width absorption lines in noisy 1D spectra, with an honest measurement of what it adds over classical methods.

| Objective | Outcome |
|---|---|
| Robust 1D pipeline (flagging, normalisation) | Per-channel S/N on the native grid; flagged channels masked; no resampling |
| Physical injection engine | Gaussian lines integrated over each channel; widths from GALHICAT; positions across the band |
| Dilated 1D CNN | Three dilated residual blocks |
| Imbalance-aware loss | Focal loss |
| Explainability | 1D Grad-CAM peaks within one channel of the dip on a real absorber |
| False-alarm rate below 0.1 per MHz | About 0.001 per MHz |
| Blind discovery of intervening absorbers; Ω_HI | Not possible with this data: DR3 `LSPW_10` covers z ≈ 0 only. Needs UHF or wide-band surveys such as ASKAP FLASH |
| Absorber kinematics (cold vs warm neutral medium) | Completeness is measured separately for narrow and broad lines. A kinematics catalogue is planned |

## 3. Data

- **Spectra.** MALS DR3 (`malsdr3v1`; Gupta et al. 2025), Galactic 21-cm window `LSPW_10`.
  - Velocity range −500 to +500 km/s (LSRK), in 5.51 km/s channels.
  - 18,948 continuum-subtracted spectra with per-channel 1σ errors, from 390 pointings.
  - Each is cropped to 180 native channels centred on v = 0. Spectra are never resampled, because resampling correlates the noise between channels.
- **Labels.** Every spectrum is matched to `MALS_GALHICAT_REL01.csv` on its extraction pixel. Using one spectrum per shared-spectrum group:

| Class | Definition | N |
|---|---|---|
| Clean field spectra | `gal_n_comp == 0` | 15,037 |
| Confirmed absorbers | `Vis_flag == True` | 3,016 |
| Artefacts (rejected candidates) | `Vis_flag == False` | 511 |

Sources, counts and checksums are in [DATA_PROVENANCE.md](DATA_PROVENANCE.md).

## 4. Methods

### 4.1 Reproducibility
- Every random number generator (Python, NumPy, PyTorch, CUDA) is seeded.
- cuDNN runs in deterministic mode.
- The data split and the data loaders use seeded generators.
- Each run writes its configuration, library versions and metrics to JSON.

With the same seed and environment, runs are bit-identical.

### 4.2 Input
The network sees per-channel S/N = continuum-subtracted flux / error. Absorption appears as a negative dip. Two checks confirm this input is sound:
- Field spectra have median S/N 0.001 and standard deviation 0.986, consistent with unit Gaussian noise.
- The median of each spectrum's deepest channel is −2.68σ for field spectra and −6.73σ for confirmed absorbers. The field value is what the minimum of 180 Gaussian samples should be.

### 4.3 Training set
Half of the clean spectra from the training pointings receive 1–3 synthetic absorption components. Each component is:
- a velocity-space Gaussian, **integrated over each 5.5 km/s channel** using the error function;
- given a FWHM drawn from the GALHICAT widths of confirmed absorbers (median 22 km/s, range 5.5–281 km/s);
- placed uniformly across the band, excluding 15 channels at each edge;
- given a peak S/N between 3 and 15.

The labels are injected (1) or not (0). **No real absorber is used for training.**

### 4.4 Model and training
- **Architecture:** a 3-tap input convolution with 32 channels, then three residual blocks (dilations 1, 2 and 4), global max-pooling and a linear output.
- **Loss:** focal loss (α = 0.25, γ = 2).
- **Optimisation:** Adam (learning rate 10⁻⁴), batch size 64, 10 epochs, gradient-norm clipping at 1.

### 4.5 Evaluation protocol
- **Split.** The 390 pointings are split 70/15/15 into train, validation and test sets (273/58/59 pointings), using three seeds (42, 1, 7). Shared-spectrum groups never cross pointings, so no spectrum appears in two splits.
- **Threshold.** Chosen on validation field spectra so that 1% of them are flagged, then applied unchanged to the test set.
- **Test metrics:**
  - recall on confirmed absorbers;
  - false-alarm rate on held-out field spectra, per spectrum and per MHz (one spectrum spans 4.68 MHz);
  - artefact rejection;
  - PR-AUC for absorbers against field spectra;
  - completeness from injection and recovery at peak S/N 2–12, for narrow (FWHM < 15 km/s) and broad (FWHM > 30 km/s) lines.

Test-set sizes:

| Split seed | Confirmed absorbers | Field spectra | Artefacts |
|---|---|---|---|
| 42 | 508 | 2,215 | 92 |
| 1 | 444 | 2,347 | 69 |
| 7 | 523 | 2,226 | 66 |

### 4.6 Baselines
- **Matched filter.** A bank of Gaussian templates (σ = 0.5–8 channels), each L2-normalised so its response to pure noise has unit variance. A spectrum's score is its most negative response, taking the best template.
- **N-sigma.** A spectrum's score is the depth of its deepest single channel.

Both baselines get the same inputs, the same threshold rule and the same injected realisations as the CNN.

### 4.7 Explainability
1D Grad-CAM on the last dilated block, applied to the highest-scoring real absorber in the test set.

## 5. Results

### 5.1 Real spectra (mean ± spread over three splits)

| Metric | CNN | Matched filter | N-sigma |
|---|---|---|---|
| Recall, confirmed absorbers | **0.702 ± 0.018** | 0.632 ± 0.024 | 0.570 ± 0.019 |
| False alarms per spectrum | 0.0041 ± 0.0006 | 0.0046 ± 0.0035 | 0.0048 ± 0.0037 |
| False alarms per MHz | 0.0009 ± 0.0001 | 0.0010 ± 0.0007 | 0.0010 ± 0.0008 |
| Artefact rejection | 0.744 ± 0.085 | 0.955 ± 0.025 | **1.000 ± 0.000** |
| PR-AUC, absorbers vs field | 0.936 ± 0.008 | **0.969 ± 0.009** | 0.953 ± 0.010 |

### 5.2 Completeness (mean over three splits)

| Peak S/N | 2 | 3 | 4 | 5 | 6 | 8 | ≥10 |
|---|---|---|---|---|---|---|---|
| Narrow, CNN | 0.037 | **0.234** | **0.596** | **0.833** | 0.929 | 0.993 | 1.000 |
| Narrow, matched filter | 0.007 | 0.035 | 0.246 | 0.656 | 0.913 | 0.997 | 1.000 |
| Narrow, N-sigma | 0.005 | 0.010 | 0.062 | 0.285 | 0.676 | 0.992 | 1.000 |
| Broad, CNN | **0.570** | 0.959 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 |
| Broad, matched filter | 0.400 | 0.930 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 |
| Broad, N-sigma | 0.007 | 0.026 | 0.179 | 0.642 | 0.960 | 1.000 | 1.000 |

### 5.3 Explainability
The test absorber is MALS J025509.78+025345.2, with a deep dip at v = −11 km/s. Grad-CAM attention peaks one channel (5.5 km/s) from the dip and is close to zero elsewhere in the band (`r2a_runs/gradcam_w2_physical_seed42.png`).

### 5.4 How the method developed

Each step is kept runnable in `r2a_pipeline.py`. The first two rows were scored with a random split and a threshold chosen on the evaluation set, so they are references, not results.

| Step | Run records | What changed | Key number |
|---|---|---|---|
| Notebook baseline, seeded | `regress_tau_seed42` | Reproducible extraction of the original notebook | recall 0.497, PR-AUC 0.945 (absorbers vs artefacts) |
| Per-channel S/N input | `w1_snr_seed42` | Input representation | recall 0.864, PR-AUC 0.973 (absorbers vs artefacts) |
| Pointing split, real false-alarm rate, baselines | `w3_pointing_snr_seed*` | Leakage-free protocol; simplified injection | completeness at S/N 3: 0.83 (one 11 km/s-wide Gaussian near the band centre) |
| **Physical injection (reported)** | `w2_physical_seed*` | Channel-integrated lines, GALHICAT widths, positions across the band; completeness split by width | Tables in 5.1 and 5.2 |

The simplified-injection step overstated the CNN's advantage. It measured completeness with a single line width placed near the band centre, and its training set included sub-channel spikes. The physical, width-resolved test replaces it.

## 6. Discussion

1. **The CNN's advantage is concentrated in weak, narrow lines.**
   - At peak S/N 3–4 it recovers narrow lines that the matched filter misses. This is the hardest regime, and the physically interesting one for cold gas.
   - For broad lines the two detectors are equivalent above S/N 3.
2. **At a fixed false-alarm rate the CNN recovers more real absorbers.** That is the operationally relevant figure for a survey pipeline.
3. **The matched filter remains a strong baseline.**
   - Its threshold-free ranking is slightly better.
   - It rejects artefacts much better. The CNN's added sensitivity costs it specificity against features that inspectors rejected.
   - Artefact-aware training is the natural next step.

## 7. Limitations

- **Galactic only.** Nothing here addresses intervening absorbers or Ω_HI.
- **Injected amplitude.** Injected lines are scaled by peak S/N, not by optical depth × continuum S/N. Completeness is therefore expressed in detector units.
- **Small artefact sample.** Only 66–92 artefacts per test split, hence the large spread in artefact rejection.
- **Limited exploration.** One architecture, no hyperparameter search, 10 epochs, three splits.
- **Grad-CAM breadth.** Grad-CAM is shown for one absorber.
- **Per-spectrum classifier.** The rate per MHz is the per-spectrum rate divided by bandwidth.
- **Resolution.** 5.5 km/s channels under-resolve the narrowest cold-gas lines.
- **Possible faint absorption in negatives.** Some `n_comp == 0` spectra may contain absorption too faint to fit.
- **Missing sightlines.** 326 GALHICAT sightlines are not served by the API.

## 8. Relation to the v0.1 prototype

An earlier prototype is preserved at git tag `v0.1-legacy`. It is superseded because its headline results do not reproduce:
- no seed was set;
- its "clean" training spectra contained real absorbers labelled as negatives;
- its blind scan ran over the training spectra;
- its false-alarm cell hard-coded zero false positives;
- its kinematic fit was hard-coded to one source;
- its Ω_HI applied an assumed 1 Jy continuum and an assumed absorption path to Galactic (z ≈ 0) gas, which is not a cosmological measurement.

## 9. Conclusion

An injection-trained 1D CNN improves completeness for weak, narrow 21-cm absorption compared with a matched filter, and recovers more real absorbers at a fixed false-alarm rate. The matched filter is as good or better on bright and broad lines and on rejecting artefacts. The pipeline is reproducible, evaluated on held-out pointings, and benchmarked against the classical detectors it would replace.

## Reproduce

See the README. The reported runs are:

```bash
python r2a_pipeline.py --seed 42 --split pointing --inject physical --gradcam
python r2a_pipeline.py --seed 1  --split pointing --inject physical
python r2a_pipeline.py --seed 7  --split pointing --inject physical
```
