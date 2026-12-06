"""Single-class 'aircraft' YOLO dataset: protocol train (+FGVC, minus near-duplicates) / protocol val.
Images resized to max side 1280, written to /home/ml/data/det80."""
import json, random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from common import protocol, load, RESULT, G80

OUT = Path('D:/ML-UQU/gpu80/data/det80')
FGVC = Path('D:/ML-UQU/gpu80/data/fgvc')


def save(rgb, boxes, split, name):
    w, h = rgb.size
    s = min(1.0, 1280 / max(w, h))
    if s < 1:
        rgb = rgb.resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)
    rgb.save(OUT / 'images' / split / name, quality=93)
    lines = [f'0 {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}'
             for x1, y1, x2, y2 in boxes if x2 > x1 and y2 > y1]
    (OUT / 'labels' / split / Path(name).with_suffix('.txt')).write_text('\n'.join(lines))


def project(args):
    row, split = args
    rgb, truth = load(row)
    save(rgb, [b for _, b in truth], split, row['file'])


def fgvc(r):
    with Image.open(FGVC / f"{r['id']}.jpg") as im:
        rgb = im.convert('RGB')
    rgb = rgb.crop((0, 0, rgb.width, rgb.height - 20))  # drop copyright banner
    save(rgb, [r['box']], 'train', f"fgvc_{r['id']}.jpg")


if __name__ == '__main__':
    for s in ('train', 'val'):
        (OUT / 'images' / s).mkdir(parents=True, exist_ok=True); (OUT / 'labels' / s).mkdir(parents=True, exist_ok=True)
    screen = json.loads((RESULT / 'direct_split_screen.json').read_text())
    exclude = {n for _, n in screen['development_training_flags']}
    spotted = random.Random(42).sample([r for r in protocol['splits']['train'] if r['truth']], 8)
    exclude.add(spotted[1]['file'])
    train = [r for r in protocol['splits']['train'] if r['file'] not in exclude and r['truth']]
    drop = set(json.loads((G80 / 'fgvc_excluded_v2.json').read_text()))
    fg = [r for r in json.loads((G80 / 'fgvc_manifest.json').read_text()) if r['id'] not in drop]
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(project, [(r, 'train') for r in train] + [(r, 'val') for r in protocol['splits']['val'] if r['truth']]))
        list(pool.map(fgvc, fg))
    (OUT / 'data.yaml').write_text(f'path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: aircraft\n')
    print('project train', len(train), 'fgvc', len(fg), 'val', len(protocol['splits']['val']))
