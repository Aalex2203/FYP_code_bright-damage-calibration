# Results

Outputs produced by the scripts in `src/`. Everything here comes from the BRIGHT authors' released cross-event (zero-shot) U-Net checkpoints, evaluated on the 11 BRIGHT events with pre-event optical and post-event SAR imagery, using a leave-one-event-out design: each event is evaluated with the checkpoint that never saw it, and calibrators for a target event are fitted only on the other 10 events.

Class indices used throughout: 0 background, 1 intact, 2 damaged, 3 destroyed (255 = ignore, excluded from all metrics).

Event names: `bata-explosion`, `beirut-explosion`, `congo-volcano`, `haiti-earthquake`, `hawaii-wildfire`, `la_palma-volcano`, `libya-flood`, `marshall-wildfire`, `morocco-earthquake`, `noto-earthquake`, `turkey-earthquake`.

## `zeroshot/`: baseline segmentation outputs

Produced by `src/run_event.py` (one run per event, Google Colab T4).

| File | Contents |
|---|---|
| `<event>_metrics.json` | Exact 4 × 4 confusion matrix over all valid pixels of the event, plus per-class IoU and F1. |
| `<event>_samples.npz` | Stratified pixel sample used by all calibration and AUC code: predicted probabilities (float16, shape N × 4), true labels, sampling weights, image index and image IDs. Up to 2,000 pixels per true class per image. The weights make weighted statistics equal full-pixel statistics. |
| `<event>_conf_per_image.npy` | Per-image confusion matrices (n_images × 4 × 4), used for image-level bootstrap of IoU/F1. |

The per-event mIoU (mean of the four class IoUs) reproduces Table 10 of the BRIGHT paper (Chen et al., 2025) to within 0.02 on all 11 events.

## `auc_table.csv`: ranking signal for rare classes

Produced by `src/auc_check.py`. Weighted one-vs-rest AUC per event for the damaged and destroyed classes, computed from the sample files. It tests whether the model ranks rare-class pixels above others even though it almost never predicts them (AUC 0.5 = no signal).

[fill in: column names]

## `calibration/`: calibration results

Produced by `src/calibrate.py`.

| File | Contents |
|---|---|
| `calibration_results.csv` | Metrics per event and method, plus the macro-average over events, with bootstrap confidence intervals. [fill in: column names] |
| `calibrator_params.json` | Fitted parameters for each target event and method (e.g. the temperature for temperature scaling), each fitted on the other 10 events only. |

Methods: `identity` (uncalibrated), temperature scaling, class-wise scaling, vector scaling with biases.

Metrics:
- top-label ECE (15 equal-width bins)
- class-wise ECE (15 equal-mass bins)
- signed class bias (mean predicted probability minus true class frequency)
- Brier score
- negative log-likelihood (NLL)

Confidence intervals come from 200 bootstrap resamples of images within each event (not pixels, because neighbouring pixels are correlated).

## `analysis/`: per-event analysis

Produced by `src/analyse.py`.

[fill in: one line per file]

## `figs/`: figures

Produced by `src/plots.py`. Figures used in the dissertation.

[fill in: one line per figure, with the dissertation figure number once fixed]

## Not included

- The BRIGHT imagery, labels and checkpoints (size and licence restrictions; see the main README).
- [fill in if applicable: any large `.npz` / `.npy` files left out because of size, and where they are kept]

## Notes on interpretation

- All metrics are pixel-level, not building-level. Connected regions in the masks are not reliable building counts.
- Events differ greatly in size (Turkey and La Palma dominate pooled pixel counts), so results are reported per event and as a macro-average over events.
- Probabilities are stored as float16, so values within about 5e-4 of 1 are rounded.
