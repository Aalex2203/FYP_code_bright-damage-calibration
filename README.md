# Class-Specific Confidence Calibration for Building Damage Assessment Across Unseen Disaster Events

Final-year project (CS3610), BSc Computer Science, Brunel University of London, 2026–27.
Author: Oleksandra Denisenko. Supervisor: Prof. Allan Tucker.

## Overview

Deep-learning models for building damage assessment can support disaster response, but people may rely on their confidence scores under time pressure. This project asks whether those confidence scores are reliable for each damage class (intact, damaged, destroyed), especially on disaster events the model has never seen, and whether post-hoc calibration makes them more reliable.

The project does **not** train a new segmentation model. It evaluates the BRIGHT authors' released cross-event (zero-shot) U-Net checkpoints on 11 disaster events with pre-event optical and post-event SAR imagery, using a leave-one-event-out design:

- Each event is evaluated with the checkpoint that was trained without it.
- Calibrators for a target event are fitted only on the held-out predictions of the other 10 events. The target event's labels are never used to fit anything.

## Research gap

Existing work covers uncertainty in disaster damage assessment, cross-disaster generalisation (BRIGHT) and probability calibration under distribution shift and in semantic segmentation. The literature reviewed so far does not clearly show a systematic, building-damage-specific evaluation that combines severity-level calibration, genuinely unseen disaster events and a comparison of post-hoc calibration methods. This is a candidate gap, not a claim that no such study exists.

- **A. Severity-specific reliability (primary):** which damage classes are most miscalibrated, and how does this change on unseen disasters?
- **B. Hidden class-level trade-offs:** can a method improve overall calibration while leaving rare damage classes unchanged or worse?
- **C. Calibration transfer:** does a calibrator fitted on other disasters still work on a new event without using its labels? The leave-one-event-out design tests this directly.

**Research question:** How does confidence calibration vary across damage severity classes and unseen disaster events, and how well do post-hoc calibration methods address these differences?

## Code attribution

| Component | Author | Location |
|---|---|---|
| U-Net model, dataset loader, transforms | BRIGHT authors (Chen et al., 2025) | `external/BRIGHT` (git submodule, pinned to commit `5926914`, unchanged) |
| Released zero-shot checkpoints | BRIGHT authors | Zenodo record [15349462](https://zenodo.org/records/15349462) (not included here) |
| BRIGHT dataset | BRIGHT authors | Zenodo / HuggingFace (not included here) |
| Everything in `src/`, `tests/`, `notebooks/` | Oleksandra Denisenko, with AI assistance declared in the dissertation | this repository |

## Repository structure

```
├── external/BRIGHT/          BRIGHT authors' code (submodule, unchanged)
├── src/                      my code
│   ├── run_event.py          inference on one held-out event: exact IoU/F1, stratified pixel samples
│   ├── auc_check.py          one-vs-rest AUC per class and event (all pixels and building pixels only)
│   ├── calibrate.py          calibrators, calibration metrics, image-level bootstrap
│   ├── analyse.py            paired per-event analysis: does each method's gain hold event by event?
│   ├── plots.py              dissertation figures
│   ├── safety/               confident-miss and confident-false-alarm analysis (script and its outputs)
│   └── finetune_after_cal1/  post-calibration fine-tuning (finetune.py, ft_utils.py)
├── notebooks/                preliminary U-Net training notebook
├── training_evidance/        logs and screenshots of my own training trials
└── results/                  outputs of the scripts in src/ (see table below)
```

**Training evidence.** Before using the released checkpoints I trained my own 6-channel U-Net (`notebooks/preliminary_unet_training.ipynb`; logs and screenshots in `training_evidance/`). With plain cross-entropy, weighted cross-entropy and damage-aware sampling, validation IoU for damaged and destroyed stayed at about 0. Training to BRIGHT's specification would take about 4–5 days per model on a Colab T4, which was not feasible for 11 events. This is why the project uses the authors' released zero-shot checkpoints.

**Results.** Class indices: 0 background, 1 intact, 2 damaged, 3 destroyed (255 ignored). Large files (`*.pth`, `*.npz`, `*.npy`) are excluded from git.

| Location | What it contains | Produced by |
|---|---|---|
| `results/zeroshot/` | Per event: exact confusion matrix, IoU and F1 (`_metrics.json`); stratified pixel sample with probabilities, labels and weights (`_samples.npz`); per-image confusion matrices for bootstrap (`_conf_per_image.npy`) | `src/run_event.py` |
| `results/auc_table.csv` | AUC per event: can the model rank each class above the others, over all pixels and over building pixels only? | `src/auc_check.py` |
| `results/auc_building_only_ci.csv` | Among building pixels only: can the model tell damaged/destroyed from intact? Building-only AUC per event with a bootstrap 95% CI over images, marked above, at or below chance (0.5) | bootstrap run in Colab (script not yet in `src/`) |
| `results/calibration/` | Metrics per event and method with bootstrap CIs (`calibration_results.csv`); fitted calibrator parameters (`calibrator_params.json`); summary tables (`table_*.csv`) | `src/calibrate.py`; tables from `results/calibration/extra.py` |
| `results/analysis/` | Paired per-event comparison against the uncalibrated model (events improved, bootstrap CI over events, sign test) and signed class bias per event | `src/analyse.py` |
| `results/figs/` | Per-class ECE, per-event change, top-label and class-wise reliability diagrams | `src/plots.py` |
| `src/safety/` | Share of truly damaged/destroyed pixels predicted background/intact with confidence > 0.9 (confident misses), and the reverse (confident false alarms), before and after temperature scaling (`confident_miss_output.txt`, `confident_miss.csv`) | `src/safety/confident_miss.py` |

## Project plan

The synopsis (October 2026) planned calibration, then saliency maps. Post-calibration fine-tuning was added afterwards, because calibration cannot change which class the model predicts.

| Stage | What | Status |
|---|---|---|
| 0. Baseline | Dataset analysis, own training trials, evaluation of the 11 released checkpoints | Done |
| 1. Calibration | Temperature, class-wise and vector scaling, fitted leave-one-event-out; per-class and per-event metrics; AUC and confident-miss analysis | Done |
| 2. Post-calibration fine-tuning | Fine-tune each zero-shot checkpoint on the other events only (control, damage-aware and focal-loss variants) to improve damaged/destroyed recall; temperature fitted on held-out source images, never the target | Code written, not yet run |
| 3. Calibration after fine-tuning | Re-run the calibration analysis on the fine-tuned models and check whether calibration can be improved further | Planned |
| 4. Saliency maps | Grad-CAM adapted to segmentation, with sanity checks, focused on confident errors | Planned |
| 5. Further fine-tuning | Only if stages 2–3 suggest it is worthwhile | Not confirmed |

## Key results

Macro-averages are over the 11 events. ECE is top-label ECE unless stated otherwise.

- **Baseline reproduced.** The released checkpoints match BRIGHT's published zero-shot U-Net mIoU to within 0.02 on all 11 events. Damaged IoU is below 0.09 on every unseen event. Destroyed IoU is about 0 except on Congo-volcano (0.57).
- **Temperature scaling improves overall calibration.** ECE falls from 0.047 to 0.028 and NLL from 0.310 to 0.243, improving on 9 of 11 events (worse on Congo-volcano and Morocco-earthquake). Class-wise and vector scaling do no better.
- **The damaged class gets slightly worse (Gap B).** After temperature scaling, class-wise ECE for damaged rises from 0.011 to 0.015 and is worse on 8 of 11 events.
- **Fewer confident misses, same recall.** Without calibration, 43% of truly damaged-or-destroyed pixels are predicted background or intact with confidence above 0.9. After temperature scaling this falls to 11%. Recall stays at about 12%, because temperature scaling does not change predicted classes. Confident false alarms on intact pixels stay below 1%.
- **Weak damage-ranking signal.** Over all pixels, the mean AUC for damaged is about 0.90. Among building pixels only, damaged-or-destroyed versus intact is clearly above chance on just 3 of 11 events (Congo, Hawaii, Morocco). Most of the all-pixel signal comes from telling buildings from background.

## Setup

```bash
git clone --recursive https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

If you cloned without `--recursive`, run `git submodule update --init`.

Data and checkpoints are not included (size and licence restrictions):

1. **Dataset:** download BRIGHT from [Zenodo (record 14619797)](https://zenodo.org/records/14619797) or [HuggingFace](https://huggingface.co/datasets/Kullervo/BRIGHT), and keep the 11 events with pre-event optical imagery. Ukraine, Mexico and Myanmar are excluded because their pre-event optical imagery is not freely redistributable.
2. **Checkpoints:** download the 11 files named `ckpt_UNet_cross_event_zeroshot_<event>.pth` from [Zenodo (record 15349462)](https://zenodo.org/records/15349462). Match this exact prefix, because a plain "unet" filter also matches the SiamAttnUNet checkpoints.
3. **BRIGHT code:** [github.com/ChenHongruixuan/BRIGHT](https://github.com/ChenHongruixuan/BRIGHT) (already included as the `external/BRIGHT` submodule). Its loader expects masks in `target/`; if your copy has `target/target/`, create a symlink or move the folder.

**Compute.** Inference and fine-tuning were run on Google Colab with a T4 GPU. Inference takes about 0.75 s per image, or about 50 minutes for all 11 events. Calibration, AUC, analysis and plotting use only the saved result files and run on a CPU in minutes.

## Reference

Chen, H., Song, J., Dietrich, O., Broni-Bediako, C., Xuan, W., Wang, J., Shao, X., Wei, Y., Xia, J., Lan, C., Schindler, K. and Yokoya, N. (2025) 'BRIGHT: A globally distributed multimodal building damage assessment dataset with very-high-resolution for all-weather disaster response', *Earth System Science Data*, 17(11), pp. 6217–6253. doi: 10.5194/essd-17-6217-2025.
