"""Namer crop dataset: ground-truth crops (6% margin), max side 512, D:/ML-UQU/military/namer/<split>/<class>/.
All 114 classes (103 military + 11 civilian families). Train and val only; test is never cropped here."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from mil_common import MIL, NAMES, split, load, crop

OUT = MIL / 'namer'


def job(args):
    img, s = args
    rgb, truth = load(img)
    n = 0
    for i, (c, b) in enumerate(truth):
        if b[2] - b[0] >= 8 and b[3] - b[1] >= 8:
            im = crop(rgb, b); im.thumbnail((512, 512), Image.Resampling.LANCZOS)
            im.save(OUT / s / NAMES[c] / f'{img.stem}_{i}.jpg', quality=94); n += 1
    return n


if __name__ == '__main__':
    for s in ('train', 'val'):
        for c in NAMES:
            (OUT / s / c).mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(12) as pool:
            print(s, 'crops', sum(pool.map(job, [(p, s) for p in split(s)])), flush=True)
    (OUT / 'done.flag').write_text('ok')
