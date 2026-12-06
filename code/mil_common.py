"""Shared helpers for the military two-stage push (native Windows).
Dataset copied out of WSL to D:/ML-UQU/military/dataset (clean split lists full_{train,val,test}.txt)."""
import sys, json, numpy as np
from pathlib import Path
from PIL import Image, ImageOps

MIL = Path('D:/ML-UQU/military')
ROOT = MIL / 'dataset'
G80 = Path('D:/ML-UQU/gpu80')
sys.path.insert(0, str(G80))
from common import iou, counts, crop  # same matching rule as civilian: one-to-one, IoU >= .5, highest score first

WSL_ROOT = '/home/ml/data/military-aircraft/dataset'


def names():
    out, on = [], False
    for line in (ROOT / 'full.yaml').read_text().splitlines():
        if line.startswith('names:'):
            on = True; continue
        if on:
            if line.startswith('- '):
                out.append(line[2:].strip().strip("'\""))
            elif line and not line.startswith(' '):
                break
    return out


NAMES = names()
CIVIL = {i for i, n in enumerate(NAMES) if n.startswith(('Boeing', 'Airbus'))}


def split(s):
    """Image paths for a split, mapped to the Windows copy."""
    rows = []
    for line in (ROOT / f'full_{s}.txt').read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        p = line.replace(WSL_ROOT, str(ROOT).replace('\\', '/'))
        if not Path(p).is_absolute():
            p = str(ROOT / p)
        rows.append(Path(p))
    return rows


def label_path(img):
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index('images')
    parts[i] = 'labels'
    return Path(*parts).with_suffix('.txt')


def load(img):
    """Upright RGB and truth [[class_index, [x1,y1,x2,y2]], ...] in pixels."""
    with Image.open(img) as im:
        rgb = ImageOps.exif_transpose(im).convert('RGB')
    w, h = rgb.size
    truth = []
    lp = label_path(img)
    if lp.exists():
        for line in lp.read_text().split('\n'):
            v = line.split()
            if len(v) == 5:
                c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:])
                truth.append([c, [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]])
    return rgb, truth
