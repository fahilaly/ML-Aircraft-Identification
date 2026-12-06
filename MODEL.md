# Saved final models

The two weight files are too large to include (366 MB together). They are frozen: these are the exact files scored on the test set.

| File | Role | Size | SHA-256 |
|---|---|---|---|
| `find_s960_best.pt` | Finder: YOLO11s, one class, 960 px (epoch 9) | 19 MB | `abab530dfaf7515aea7f3613be5fedfcf95a641f8e90fa6f8910054561a83f4a` |
| `namer_vitb336_best.pt` | Namer: DINOv2 ViT-B/14, 114 classes, 336 px (epoch 12) | 347 MB | `415d0e667b6b2157c71fe8babaa538c1e740ab6ed1799b83194c2123ba24aaf1` |

**Download link:** [ADD LINK HERE: Google Drive, OneDrive or Hugging Face]

The same hashes are recorded in `results/test/frozen.json`, which was written before the test set was scored.

## Frozen inference settings

- Finder: input 960 px, non-maximum suppression IoU 0.6, keep boxes with confidence of at least 0.15.
- Namer: crops at margins 0%, 6% and 15%, each also mirrored; average the six probability vectors; report the top class when its probability is at least 0.20.
- High-precision alternative: finder confidence of at least 0.40.

## Use

See "Run inference with the saved models" in `README.md`.
