# Validation comparison

All models in the table were evaluated on the cleaned validation split. Metrics below are from the final saved best checkpoint, except the baseline metrics, which are from its validation record. Percent values are fractions multiplied by 100. The baseline uses macro precision and recall; YOLO reports aggregate detection precision and recall, so compare those two columns with care. The initial test evaluation is reported separately below. Further development now uses validation only; the test split is already exposed.

| Model | Input | Precision (%) | Recall (%) | mAP50 (%) | mAP50-95 (%) | Training time (min) | Peak GPU allocated (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority-class fixed-box baseline | n/a | 0.0015 | 0.0183 | 0.000067 | 0.000007 | n/a | n/a |
| YOLO11n reference, 20 epochs | 320 px | 19.59 | 19.09 | 11.82 | 9.45 | 41.7 | 1.17 |
| YOLO11n resolution experiment, 20 epochs | 640 px | 22.32 | 27.19 | 17.73 | 15.15 | 125.1 | 4.16 |
| YOLO11n no-mosaic experiment, 20 epochs | 320 px | 19.47 | 17.84 | 10.33 | 8.44 | 39.3 | 1.16 |
| YOLO11n longer development, 100 epochs | 640 px | 47.37 | 42.60 | 44.30 | 38.75 | ~626* | 4.21 |
| YOLO11s longer development, 100 epochs | 640 px | 59.69 | 49.95 | 55.17 | 49.29 | ~335 final segment only | 7.47 final segment |

Among the initial 20-epoch comparisons, 640 pixels improved validation mAP50-95 by 5.69 percentage points over the reference. It used about three times the training time and more GPU memory. Disabling mosaic at 320 pixels lowered mAP50-95 by 1.02 points. The initial test evaluation used the 20-epoch 640-pixel checkpoint. The later 100-epoch checkpoint improved validation mAP50-95 by a further 23.60 points. See `../IMPROVEMENT_PLAN.md` for the evaluation limits.

YOLO11s improved saved-checkpoint validation mAP50-95 by 10.54 points over YOLO11n at the same 100-epoch cap and input size. Its final runtime record covers the resume from epoch 60. The [error analysis](diagnostics/yolo11s_long100_findings.md) compares both models on the same validation objects and identifies type confusion and small-object misses.

Run records, configurations, epoch CSVs, learning curves, PR curves, and normalized confusion matrices are kept in the adjacent experiment folders. Their `experiment_record.json` files contain the precise final saved-checkpoint metrics, runtime, software versions, and checkpoint paths. The epoch-20 rows in `results.csv` can differ slightly from the saved best-checkpoint validation figures shown here.

\* Approximate active time combines the last recorded 11,510 seconds before interruption with 26,062 seconds after resuming. The final experiment record measures the resumed process only. The CSV time counter restarts after the interruption. The earlier test result applies to the 20-epoch checkpoint.

## Frozen test result

After selecting the 640-pixel model using validation mAP50-95, one final evaluation on the untouched test split gave precision 22.74%, recall 29.68%, mAP50 19.84%, and mAP50-95 16.70%. The 1,694 test images contain 3,045 objects from 112 classes. WZ9 and Z21 have no test examples, so class-averaged test metrics cover the 112 represented classes. Full details and limitations are in [the test evaluation record](test/test_evaluation.json).
