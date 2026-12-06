"""Shared helpers for the GPU 80% push (runs in WSL). Mirrors correct_civilian_family.py logic."""
import json, numpy as np
from pathlib import Path
from PIL import Image, ImageOps

PROJECT = Path('C:/path/to/Project')
RESULT = PROJECT / 'results/diagnostics/civilian_correction'
BASE = Path('D:/ML-UQU/amd/family-finish-cpu')
WORK = Path('D:/ML-UQU/amd/civilian-family-correction')
G80 = Path('D:/ML-UQU/gpu80')
NAMES = ['737', '747', '757', '767', '777', '787', 'A320', 'A330', 'A340', 'A350', 'A380']
protocol = json.loads((RESULT / 'protocol.json').read_text())


def locate(row):
    for folder in (BASE / 'val', WORK / 'photos'):
        p = folder / row['file']
        if p.exists():
            return p
    raise FileNotFoundError(row['file'])


def oriented_truth(row, orientation):
    w, h = row['width'], row['height']
    def point(x, y):
        return {1: (x, y), 2: (w - x, y), 3: (w - x, h - y), 4: (x, h - y), 5: (y, x),
                6: (h - y, x), 7: (h - y, w - x), 8: (y, w - x)}[orientation]
    out = []
    for fam, (x1, y1, x2, y2) in row['truth']:
        xx, yy = zip(point(max(0, x1), max(0, y1)), point(min(w, x2), min(h, y2)))
        out.append([fam, [min(xx), min(yy), max(xx), max(yy)]])
    return out


def load(row):
    """Return upright RGB image and truth boxes in its coordinates."""
    with Image.open(locate(row)) as im:
        o = int(im.getexif().get(274, 1))
        truth = oriented_truth(row, o)
        rgb = ImageOps.exif_transpose(im).convert('RGB')
    return rgb, truth


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def counts(truth, preds, label=True):
    """One-to-one matching, IoU>=.5, highest score first. preds: [{box, family, score}].
    Returns (correct, annotated, emitted). label=False ignores family (localization only)."""
    used = set()
    for p in sorted(preds, key=lambda p: -p['score']):
        best, bj = 0.5, None
        for j, (fam, b) in enumerate(truth):
            if j in used or (label and fam != p['family']):
                continue
            v = iou(p['box'], b)
            if v >= best:
                best, bj = v, j
        if bj is not None:
            used.add(bj)
    return np.array([len(used), len(truth), len(preds)])


def crop(rgb, box, margin=0.06):
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    return rgb.crop((max(0, int(x1 - mx)), max(0, int(y1 - my)), min(rgb.width, int(x2 + mx)), min(rgb.height, int(y2 + my))))
