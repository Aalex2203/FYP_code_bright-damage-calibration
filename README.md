# Class-Specific Confidence Calibration for Building Damage Assessment Across Unseen Disaster Events

Final-year project (CS3610), BSc Computer Science, Brunel University of London, 2026–27.
Author: Oleksandra Denisenko. Supervisor: Prof. Allan Tucker.

## Overview

Deep-learning models for building damage assessment can support disaster response, but people may rely on their confidence scores under time pressure. This project asks whether those confidence scores are reliable for each damage class (intact, damaged, destroyed), especially on disaster events the model has never seen, and whether post-hoc calibration makes them more reliable.

The project does **not** train a new segmentation model. It evaluates the BRIGHT authors' released cross-event (zero-shot) U-Net checkpoints on 11 disaster events with pre-event optical and post-event SAR imagery, using a leave-one-event-out design:

- Each event is evaluated with the checkpoint that was trained without it.
- Calibrators for a target event are fitted only on the held-out predictions of the other 10 events. The target event's labels are never used to fit anything.

## Code attribution

| Component | Author | Location |
|---|---|---|
| U-Net model, dataset loader, transforms | BRIGHT authors (Chen et al., 2025) | `external/BRIGHT` (git submodule, pinned to commit `5926914`, unchanged) |
| Released zero-shot checkpoints | BRIGHT authors | Zenodo record [15349462](https://zenodo.org/records/15349462) (not included here) |
| BRIGHT dataset | BRIGHT authors | Zenodo / HuggingFace (not included here) |
| Everything in `src/`, `tests/`, `notebooks/` | Oleksandra Denisenko, with AI assistance declared in the dissertation | this repository |

## Repository structure

```
├── external/BRIGHT/   BRIGHT authors' code (submodule, unchanged)
├── src/               my code
│   ├── run_event.py   inference on one held-out event; exact confusion matrix, IoU, F1; stratified pixel sampling
│   ├── auc_check.py   weighted one-vs-rest AUC per class and event (is there ranking signal for rare classes?)
│   ├── calibrate.py   calibrators, calibration metrics, image-level bootstrap
│   ├── analyse.py     [fill in: e.g. per-event and paired analysis]
│   └── plots.py       [fill in: e.g. reliability diagrams and per-class ECE plots]
├── results/
│   ├── zeroshot/      per-event metrics from the released checkpoints
│   ├── calibration/   calibration results and fitted calibrator parameters
│   ├── analysis/      per-event analysis tables
│   └── figs/          figures used in the dissertation
├── tests/             tests on synthetic data
├── notebooks/         Colab notebooks
└── docs/              notes, including the preliminary training trials
```

## Method summary

- **Data:** 11 BRIGHT events with both pre-event optical and post-event SAR imagery (3,395 images). Three events (Ukraine, Mexico, Myanmar) are excluded because their pre-event optical imagery is not freely redistributable. Classes: 0 background, 1 intact, 2 damaged, 3 destroyed, 255 ignore.
- **Model input:** 6 channels (pre-event RGB + post-event SAR repeated to 3 channels), 1024 × 1024 tiles, ImageNet normalisation, as in BRIGHT.
- **Segmentation metrics:** per-class IoU and F1, computed exactly over all valid pixels.
- **Calibration methods:** identity (uncalibrated), temperature scaling, class-wise scaling, vector scaling with biases. Fitted by weighted negative log-likelihood (L-BFGS) on stratified pixel samples, each training event given equal weight.
- **Calibration metrics:** top-label ECE (15 equal-width bins), class-wise ECE (15 equal-mass bins), signed class bias, Brier score, NLL. Confidence intervals from bootstrap over images (not pixels, because neighbouring pixels are correlated). Results reported per event and macro-averaged over events.

## Key results (so far)

- The released checkpoints reproduce BRIGHT's published zero-shot U-Net results to within 0.02 mIoU on all 11 events, which validates the data, preprocessing and scoring.
- Damaged-class IoU is close to 0 on almost every unseen event, but the model still ranks rare-class pixels well (mean AUC about 0.90 for damaged, 0.87 for destroyed).
- Temperature scaling reduces overall ECE from 0.0468 to 0.0276 and NLL from 0.310 to 0.2425. Class-wise and vector scaling do no better, and rare-class calibration is not clearly improved.

Full results and discussion are in the dissertation.

## Setup

```bash
git clone --recursive https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

If you cloned without `--recursive`, run `git submodule update --init`.

Data and checkpoints are not included (size and licence restrictions):

1. Download the BRIGHT dataset (see the [BRIGHT repository](https://github.com/ChenHongruixuan/BRIGHT)) and keep the 11 events listed above.
2. Download the 11 files named `ckpt_UNet_cross_event_zeroshot_<event>.pth` from Zenodo record 15349462. Match this exact prefix: a plain "unet" filter also matches SiamAttnUNet checkpoints.
3. The BRIGHT loader expects the masks in `target/`. If your copy has `target/target/`, create a symlink or move the folder.

The experiments were run on Google Colab with a T4 GPU. Inference takes about 0.75 s per image (about 50 minutes for all 11 events). Calibration and analysis run on CPU from the saved result files.

## How to run

[fill in: the exact commands and arguments for each script, in order]

1. `src/run_event.py`: run once per event; writes `<event>_metrics.json`, `<event>_samples.npz` and `<event>_conf_per_image.npy` to `results/zeroshot/`.
2. `src/auc_check.py`: reads the sample files; writes the AUC table.
3. `src/calibrate.py`: fits and evaluates calibrators; writes `results/calibration/`.
4. `src/analyse.py` and `src/plots.py`: produce tables and figures.

## Licence

My code is released under the [fill in: e.g. MIT] licence (see `LICENSE`). The BRIGHT code, dataset and checkpoints remain under their authors' own licences; see `external/BRIGHT/LICENSE` and the dataset pages. Some source imagery has redistribution restrictions, so no imagery is included in this repository.

## Reference

Chen, H., Song, J., Dietrich, O., Broni-Bediako, C., Xuan, W., Wang, J., Shao, X., Wei, Y., Xia, J., Lan, C., Schindler, K. and Yokoya, N. (2025) 'BRIGHT: A globally distributed multimodal building damage assessment dataset with very-high-resolution for all-weather disaster response', *Earth System Science Data*, 17(11), pp. 6217–6253. doi: 10.5194/essd-17-6217-2025.
