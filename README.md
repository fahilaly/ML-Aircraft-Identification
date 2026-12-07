# AI4201 Group Project: Detection and Type Identification of Military and Civil Aircraft (Track B)

A two-stage system: a YOLO11s **finder** locates aircraft, and a DINOv2 ViT-B/14 **namer** names each one (103 military types and 11 civilian airliner families).

| Test set (1,694 photos, 2,879 military aircraft) | Identified | Precision | mAP50 |
|---|---|---|---|
| Baseline: single-stage YOLO11s | 57.6% | 61.7% | 56.6% |
| **Two-stage system (this project)** | **90.1%** | **91.3%** | **90.7%** |

| Civil airliners in the test set (166 aircraft, 11 families) | Identified | Precision |
|---|---|---|
| Baseline: single-stage YOLO11s | 29.5% | 31.8% |
| Two-stage military model above, same weights | 80.1% | 82.1% |
| **Dedicated civil pipeline** | **86.1%** | **80.3%** |

"Identified" means the type is correct and the box overlaps the labelled box with IoU of at least 0.50.

## Links

- Dataset (original page): https://www.kaggle.com/datasets/a2015003713/militaryaircraftdetectiondataset
- Dataset (copy we downloaded): https://huggingface.co/datasets/a2015003713/military-aircraft-detection-dataset
- Source code: https://github.com/fahilaly/ML-Aircraft-Identification
- Trained models: https://huggingface.co/Fahilaly/ML-Aircraft-Identification (details in `MODEL.md`)

## What is in this folder

| Item | Where |
|---|---|
| Final report (D7) | `AI4201_Project_Report.pdf` |
| Project proposal (D1) | `AI4201_Project_Proposal.pdf` |
| Demo app (choose a photo, see the result) | `demo/` |
| Source code | `code/` |
| Dataset link, dataset card and preparation steps (D2) | `DATA.md` |
| Saved models and how to get them | `MODEL.md` |
| Results: tables, plots, sample predictions, logs | `results/` |
| Team record and peer-assessment form (D9) | `team/` |
| Python packages | `requirements.txt` |

Presentation slides are submitted separately.

## Setup

1. Install Python 3.12 and a PyTorch build for your GPU (see `requirements.txt`). We used an AMD Radeon RX 7800 XT (16 GB) with PyTorch 2.9.1 + ROCm 7.2.1 on Windows 11. An NVIDIA GPU with the standard CUDA build of PyTorch also works. Inference runs on CPU, slowly.
2. `pip install -r requirements.txt`
3. Clone DINOv2 (`git clone https://github.com/facebookresearch/dinov2`) and download `dinov2_vitb14_pretrain.pth` from that repository's model table.
4. Choose a working folder (we used `D:/ML-UQU/military`) and copy everything in `code/` and `code/shared/` into it.
5. Edit the paths at the top of these files to match your machine:
   - `mil_common.py`: `MIL` (working folder) and `G80` (folder holding `common.py` and `train_cls.py`; it can be the same folder).
   - `train_cls.py` and `train_namer.py`: `REPO` (DINOv2 clone) and `WEIGHTS` (the `.pth` file).
   - The GPU lock file path `D:/ML-UQU/gpu80/gpu.lock` in the training and evaluation scripts (any writable path).
   - Any other path that starts with `D:/ML-UQU/`. These are the folders on our machine. Search the `code/` folder for `D:/ML-UQU` and replace each one: `train_find.py`, `train_namer.py`, `mil_app.py`, `run_all.ps1`, `shared/common.py` and the scripts in `civilian/` have their own.
   - The training and scoring scripts lock the GPU with a Windows-only call (`msvcrt`), so they run on Windows as written.
6. Get the dataset and the models as described in `DATA.md` and `MODEL.md`.

## Try the demo

The quickest way to see the system work is the demo app in `demo/`. It needs only the packages in `requirements.txt`: it downloads the trained models by itself on the first run.

```
cd demo
python aircraft_identifier.py
```

Pick the military or civil mode, choose any aircraft photo, and the app shows a box, a type and a confidence for each aircraft. Details: `demo/README.md`.

## Run inference with the saved models

Put `find_s960_best.pt` at `runs/find_s960/weights/best.pt` and `namer_vitb336_best.pt` at `runs/namer_vitb336/best.pt` inside the working folder. These two files are enough for `mil_predict.py`. The portable app in `demo/` needs no manual download and covers both the military and the civil models. Then:

```
python mil_predict.py path\to\photo_or_folder
```

Annotated copies are written to `try_out/`, and the type, confidence and next two guesses for each aircraft are printed. For a point-and-click window, run `python mil_app.py` and choose a photo.

## Reproduce the experiments

Run from the working folder, in this order. All randomness uses seed 42.

| Step | Command | Output |
|---|---|---|
| 1. Download and clean the dataset | `python prepare_dataset.py --mode full`, then `python finalize_dataset.py` | `dataset/` with `full_train.txt`, `full_val.txt`, `full_test.txt` |
| 2. Baseline detector (YOLO11s, 114 classes, 640 px, 100 epochs) | `python train_detector.py --config development_yolo11s_long100_640_seed42.json` (file in `results/earlier_experiments/`; edit its paths) | `runs/development_yolo11s_long100_640_seed42/weights/best.pt` |
| 3. One-class finder data | `python prep_find.py` | `find/` |
| 4. Aircraft crops for the namer | `python prep_namer.py` | `namer/train`, `namer/val` |
| 5. Leak check (threshold 0.93) and removal | `python mil_leak.py`, then `python exclude_find.py` | `leak.json` |
| 6. Score the baseline on validation | `python eval_baseline.py` | `baseline_val.json` |
| 7. Train the finder (960 px, 12 epochs) | `python train_find.py` | `runs/find_s960/` |
| 8. Train the namer (336 px, 12 epochs) | `python train_namer.py 336 12 namer_vitb336` | `runs/namer_vitb336/` |
| 9. Two-stage predictions on validation | `python mil_dev_cache.py runs/find_s960/weights/best.pt cache/two_stage_val.pkl runs/namer_vitb336/best.pt` | `cache/two_stage_val.pkl` |
| 10. Choose thresholds on validation | `python mil_sweep.py cache/two_stage_val.pkl` | `sweep_two_stage_val.json` |
| 11. Final test, once | `python eval_baseline.py <baseline best.pt> test --test`, then `python mil_final_test.py` | `results_test/` |
| 12. Error analysis and report figures | `python mil_error_analysis.py`, `python mil_report_assets.py`, `python arch_fig.py` | `results_test/analysis/`, `report_assets/` |

`run_all.ps1` runs steps 3 to 8 unattended on Windows and resumes after an interruption. Both training scripts save progress and continue from the last save point when restarted. `mil_final_test.py` writes the frozen settings and weight hashes first and refuses to run a second time.

Approximate time on our GPU: baseline over 6 hours, finder 4 hours, namer 15 to 33 hours, validation and test scoring about 15 minutes each.

## Civil aviation pipeline

The dedicated civil pipeline uses the same find-then-name design with its own finder and two namers (11 airliner families plus an "other" class). Its code is in `code/civilian/` and its frozen settings and results are in `results/civilian/`.

| Step | Script |
|---|---|
| Build finder and namer data | `prep_det.py`, `prep_cls.py`, `prep_fgvc.py`, `prep_other.py` |
| Train the finder and the namers | `train_det_win.py`, `train_cls_aug.py` |
| Choose settings on validation | `eval_dev.py`, `ana_v4.py` |
| Frozen evaluation | `final_eval.py` (settings in `results/civilian/final_config.json`) |

`mil_app.py` offers both modes in one window: military aircraft and civil aviation.

## Notes

- The dataset has no declared licence, so no dataset images are included except the small annotated examples inside the report figures.
- The earlier exploratory runs (YOLO11n at 320 and 640 pixels, mosaic off, 100 epochs) are summarised in `results/earlier_experiments/comparison.md`.
