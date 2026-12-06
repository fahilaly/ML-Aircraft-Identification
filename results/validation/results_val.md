# Military two-stage system: validation results (2026-12-06)

Scoring rule: an aircraft counts as identified when the predicted type is correct and the box overlaps the true box by IoU >= 0.50
(one-to-one, highest score first). Military truth only: 7,848 military aircraft in 4,661 validation photos.

| System | Settings | Identified (recall) | Precision |
|---|---|---|---|
| Baseline: single YOLO11s, 114 classes, 640 px | cutoff .30 | 4,556 (58.1%) | 62.8% |
| Baseline | cutoff .50 | 3,920 (49.9%) | 76.1% |
| **Two-stage: YOLO11s finder 960 px + DINOv2 ViT-B/14 namer 336 px** | det .15, cls .2 (main) | **7,157 (91.2%)** | **91.3%** |
| Two-stage | det .40, cls .2 (high precision) | 7,009 (89.3%) | 96.2% |
| Two-stage | det .05, cls 0 (max recall) | 7,315 (93.2%) | 74.9% |

Without validation photos that have a near-twin in training (leak check, cosine >= 0.93; 4,275 photos, 7,068 aircraft):
main point 90.4% at 90.9% precision; high-precision point 88.5% at 96.0%. The leak lifts the score by under 1 point.

Parts:
- Finder (single class, 12 epochs from the YOLO11s baseline weights, 478 leak-flagged training photos removed):
  best epoch 9, box precision 96.6%, box recall 91.1%, mAP50 96.4%, mAP50-95 82.9%.
- Namer (114 classes, 12 epochs, heavy augmentation, leak-flagged crops removed): 96.4% of validation crops named correctly.
- Inference: namer probabilities averaged over three crop margins (0, 6%, 15%) and a horizontal flip.

Caveats: settings and checkpoints were chosen on validation, so these numbers are slightly optimistic.
The test set is scored once by mil_final_test.py with the settings frozen in results_test/frozen.json.

# Test set: scored once, 2026-12-06 05:00 (settings frozen in results_test/frozen.json beforehand)

2,879 military aircraft in 1,694 test photos. "Without near-twins" drops the 180 test crops' photos that have a near-duplicate in training (2,580 aircraft left).

| System | Identified | Precision | Without near-twins |
|---|---|---|---|
| Baseline YOLO11s, cutoff .30 | 1,659 (57.6%) | 61.7% | 56.1% at 61.2% |
| Baseline YOLO11s, cutoff .50 | 1,465 (50.9%) | 75.9% | 49.1% at 75.4% |
| **Two-stage, main (det .15, cls .2)** | **2,593 (90.1%)** | **91.3%** | 89.2% at 90.5% |
| Two-stage, high precision (det .40, cls .2) | 2,532 (87.9%) | 95.1% | 86.9% at 94.6% |
| Two-stage, max recall (det .05, cls 0) | 2,648 (92.0%) | 73.6% | 91.3% at 71.7% |

Test matches validation within about 1 point, so the validation tuning did not overfit.
Full numbers: results_test/test_results.json; predictions: results_test/test_predictions.pkl.

# Error analysis (test, main point; from the frozen predictions, no new test runs)

Of 2,879 military aircraft: 2,593 identified (90.1%), 44 found but given the wrong type (1.5%), 242 not found (8.4%).
So almost all remaining errors come from the finder (missed or badly boxed aircraft), not the namer.

- Size: recall is 80.9% for the smallest fifth of aircraft (under ~9,500 px area, about 100x100) and 90-94% for the rest.
- Weakest types (>= 10 test aircraft): Su24 56.6% (23 of 53 missed), FCK1 61.5%, JF17 68.8%, C390 75%, EF2000 76.4%, Mig29 76.5%, J20 78.8%, J10 80%.
- Wrong-type mix-ups are rare and between look-alikes: F35->F22, JF17->Tejas, Mig29->Su34, FCK1->T50, Mi28->AH64, AG600->Be200, EF2000->Rafale (1-2 each).
- Learning curves: the finder levelled off after about epoch 7; the namer kept improving slowly to epoch 12 (75.9% -> 96.4%) with no sign of overfitting.

Files in results_test/analysis: per_type.csv, errors.json, confusion_test.png, learning_curves.png, size_recall.png (script: mil_error_analysis.py).
