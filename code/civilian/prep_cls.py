"""Family crop dataset: ground-truth crops (6% margin), max side 512, D:/ML-UQU/gpu80/data/cls80/<split>/<family>/.
train = protocol train (screened) + FGVC (minus near-duplicates); val = protocol val."""
import json, random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from common import protocol, load, crop, RESULT, G80, NAMES

OUT = Path('D:/ML-UQU/gpu80/data/cls80')
FGVC = Path('D:/ML-UQU/gpu80/data/fgvc')


def put(img, split, fam, name):
    img.thumbnail((512, 512), Image.Resampling.LANCZOS)
    img.save(OUT / split / fam / name, quality=94)


def project(args):
    row, split = args
    rgb, truth = load(row)
    for i, (fam, b) in enumerate(truth):
        if b[2] - b[0] >= 8 and b[3] - b[1] >= 8:
            put(crop(rgb, b), split, fam, f"{Path(row['file']).stem}_{i}.jpg")


def fgvc(r):
    with Image.open(FGVC / f"{r['id']}.jpg") as im:
        rgb = im.convert('RGB')
    put(crop(rgb, r['box']), 'train', r['family'], f"fgvc_{r['id']}.jpg")


if __name__ == '__main__':
    for s in ('train', 'val'):
        for f in NAMES:
            (OUT / s / f).mkdir(parents=True, exist_ok=True)
    screen = json.loads((RESULT / 'direct_split_screen.json').read_text())
    exclude = {n for _, n in screen['development_training_flags']}
    exclude.add(random.Random(42).sample([r for r in protocol['splits']['train'] if r['truth']], 8)[1]['file'])
    drop = set(json.loads((G80 / 'fgvc_excluded_v2.json').read_text()))
    fg = [r for r in json.loads((G80 / 'fgvc_manifest.json').read_text()) if r['id'] not in drop]
    jobs = [(r, 'train') for r in protocol['splits']['train'] if r['file'] not in exclude] + [(r, 'val') for r in protocol['splits']['val']]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(project, jobs)); list(pool.map(fgvc, fg))
    for s in ('train', 'val'):
        print(s, {f: len(list((OUT / s / f).iterdir())) for f in NAMES})
