# Saved final models

The weight files are too large to include (366 MB for the military system, 712 MB for the civil pipeline). They are frozen: these are the exact files scored on the test set.

| File | Role | Size | SHA-256 |
|---|---|---|---|
| `find_s960_best.pt` | Finder: YOLO11s, one class, 960 px (epoch 9) | 19 MB | `abab530dfaf7515aea7f3613be5fedfcf95a641f8e90fa6f8910054561a83f4a` |
| `namer_vitb336_best.pt` | Namer: DINOv2 ViT-B/14, 114 classes, 336 px (epoch 12) | 347 MB | `415d0e667b6b2157c71fe8babaa538c1e740ab6ed1799b83194c2123ba24aaf1` |

**Civil pipeline**

| File | Role | Size | SHA-256 |
|---|---|---|---|
| `det_s960_v2_best.pt` | Civil finder: YOLO11s, 960 px | 19 MB | `6907b14cb1501d249d29a0df7a65d2f7935f616d428223cff5c2d5035127b114` |
| `cls_vitb336_v3other_best.pt` | Civil namer 1: DINOv2 ViT-B/14, 11 families plus "other" | 346 MB | `117680445aef4e39a6c784e038333f040793817753a7644a55e679119d944c21` |
| `cls_vitb336_v4aug_final.pt` | Civil namer 2: same architecture, stronger augmentation | 346 MB | `556bac2f59e232f65ad9616cb492abbe8788dc5c5c67e1dc3fc6062f87a6ca08` |

**Download:** https://huggingface.co/Fahilaly/ML-Aircraft-Identification (folders `military/` and `civil/`). The checksums above identify the exact files.

The military hashes are recorded in `results/test/frozen.json`, written before the test set was scored. The civil hashes are in `results/civilian/final_config.json`.

## Frozen inference settings (military system)

- Finder: input 960 px, non-maximum suppression IoU 0.6, keep boxes with confidence of at least 0.15.
- Namer: crops at margins 0%, 6% and 15%, each also mirrored; average the six probability vectors; report the top class when its probability is at least 0.20.
- High-precision alternative: finder confidence of at least 0.40.

## Frozen inference settings (civil pipeline)

- Finder: input 960 px, non-maximum suppression IoU 0.6, keep boxes with confidence of at least 0.15.
- Namers: average of the two namers over margins 0%, 6% and 15%, each also mirrored; a box whose top class is "other" is dropped.

## Use

See "Run inference with the saved models" in `README.md`.
