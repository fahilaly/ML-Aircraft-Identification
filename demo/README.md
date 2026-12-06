# Aircraft Identifier (demo)

![The demo app](screenshot.png)

A small window where you choose a photo and see every aircraft boxed and named. It has two modes:

| Mode | Names | Models used |
|---|---|---|
| Military aircraft | 103 military types and 11 airliner families | finder + namer (366 MB) |
| Civil aviation | 11 airliner families | finder + two namers (712 MB) |

The settings are the frozen ones used for the test results in the report.

## Run it

1. Install Python 3.12 and the packages in `../requirements.txt` (PyTorch first, for your GPU or for CPU).
2. Double-click `Run Demo.bat`, or run:

```
python aircraft_identifier.py
```

3. Wait for "Ready", pick a mode, click **Choose photo...** and select any aircraft photo.

The first run downloads the model files from https://huggingface.co/Fahilaly/ML-Aircraft-Identification into a `models` folder next to the script, and the DINOv2 code from GitHub. It needs an internet connection that one time. Later runs work offline.

With a GPU a photo takes about a second. Without one it still works, more slowly.

## What you see

- A green box and a label on each aircraft: the type and the namer's probability.
- Below the photo, a numbered list with the next two guesses for each aircraft.
- **Save result...** saves the annotated photo.

## Without the window

```
python aircraft_identifier.py --image photo.jpg --mode military --out result.jpg
```

Use `--mode civil` for the civil pipeline.

## Limits

- It knows only the 114 classes it was trained on. Another aircraft gets the nearest known name.
- Small, distant or hidden aircraft may be missed.
- The civil mode names the family (737), not the variant (737-800).
