# Dataset card and preparation (D2)

## Source

- **Name:** Military Aircraft Detection Dataset (uploader `a2015003713`).
- **Original page:** https://www.kaggle.com/datasets/a2015003713/militaryaircraftdetectiondataset
- **Copy we downloaded:** https://huggingface.co/datasets/a2015003713/military-aircraft-detection-dataset, revision `0cb9ddd0c66336d1eef068b3a4c8ca0728349f8b`.
- **Licence:** none is declared in the mirror's card, files or annotation metadata, so the original usage conditions are unverified. We therefore do **not** redistribute the images. Download them from the source.

## Contents

- Photographs collected from the open web: ground shots, air-to-air, air shows, satellite views, night images, screenshots. Image sizes vary.
- Labels: bounding boxes with one of **114 class names**: 103 military aircraft types (for example F16, Su34, C130, AH64) and 11 civilian airliner families (Boeing 737/747/757/767/777/787, Airbus A320/A330/A340/A350/A380).
- A label names the aircraft type. It does not name the variant (F-16C against F-16D).

## Split used

The dataset ships with train, validation and test lists. After cleaning:

| Split | Photographs | Labelled aircraft | Classes present | Used for |
|---|---|---|---|---|
| Train | 18,927 | 34,047 | 114 | fitting weights |
| Validation | 4,661 | 8,206 | 114 | every design and threshold choice |
| Test | 1,694 | 3,045 (2,879 military, 166 civilian) | 112 (no WZ9 or Z21) | final evaluation only |

## Class balance and object size

- Training aircraft per class: smallest 18, median 226, largest 1,565 (an 86-fold range). See `results/figures/class_balance.png`.
- Aircraft box size (validation sample, original pixels, square root of area): 10% under 64 px, median 235 px, 10% over 873 px.

## Cleaning and leakage checks

1. **Decode and dimension check.** Every image was opened and compared with its annotation. 3 images with mismatched dimensions were removed.
2. **Cross-split duplicate check by perceptual hash.** 1 exact duplicate group and 160 similar pairs were found in the source; 101 images were excluded. No exact or hash-level duplicates remain across splits. Records: `results/earlier_experiments/*leakage_audit.json`, `quarantined_images.json`.
3. **Aircraft-level near-duplicate check.** Every validation and test aircraft crop was compared with all 34,026 training crops using pretrained DINOv2 features (cosine similarity, maximum over a mirror flip). At threshold 0.93 (chosen by looking at pairs), 532 of 8,203 validation crops and 180 of 3,044 test crops had a near-twin in training.
   - The 478 training photographs involved were removed from finder and namer training.
   - Test results are also reported with the flagged test photographs excluded.
   - Code: `code/mil_leak.py`, `code/exclude_find.py`.

These checks reduce leakage but cannot prove that no two photographs of the same event sit in different splits.

## Preprocessing

- Images are rotated upright using their EXIF tag.
- Finder: letterbox resize to 960 px (YOLO default augmentation during training).
- Namer: each labelled box is cropped with a 6% margin, padded to a square and resized to 336 px, then normalised with the ImageNet mean and standard deviation. These constants are fixed, so nothing is fitted on validation or test data.
- Namer training augmentation: random crop and scale, flip, rotation, colour jitter, blur, low-resolution simulation, grayscale, random erasing. Classes are sampled with probability proportional to 1/sqrt(class count).

## Preparation steps

1. `python prepare_dataset.py --mode full` downloads the pinned revision, converts the annotations to YOLO format and runs checks 1 and 2.
2. `python finalize_dataset.py` writes `full_train.txt`, `full_val.txt`, `full_test.txt` and `full.yaml`.
3. `python prep_find.py` builds the one-class finder dataset.
4. `python prep_namer.py` cuts the aircraft crops for the namer.
5. `python mil_leak.py` then `python exclude_find.py` runs check 3 and removes the flagged training photographs.

Data loading code: `code/mil_common.py` (`split`, `load`) returns each image upright with its boxes in pixels.

## Known limitations

- Strong class imbalance; two classes have no test examples.
- Some labels are wrong or partial (boxes covering part of an aircraft, boxes on non-aircraft content).
- All splits come from the same web collection, so results on other cameras or sensors will differ.
