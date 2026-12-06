"""Collect FGVC-Aircraft photos (all splits) for the nine project families that FGVC covers.

Output: /home/ml/data/fgvc-all/<id>.jpg (copyright banner kept; boxes exclude it)
        D:/ML-UQU/gpu80/fgvc_manifest.json  [{id, family, box:[x1,y1,x2,y2], width, height}]
FGVC has no 787 or A350; those stay with the project's own photos.
"""
import json, tarfile, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep
from urllib.request import urlopen
from PIL import Image

ANN = Path('/home/ml/data/fgvc-annotations.tar.gz')
OLD = Path('/home/ml/data/fgvc-airliner-train')
OUT = Path('/home/ml/data/fgvc-all')
MANIFEST = Path('/mnt/d/ML-UQU/gpu80/fgvc_manifest.json')
BASE = ('https://huggingface.co/datasets/chocp/fgvc-aircraft-2013b/resolve/'
        '45ab388a02c33b5238e2452da03b0da5a48afdf3/data/images')
MAP = {'Boeing 737': '737', 'Boeing 747': '747', 'Boeing 757': '757', 'Boeing 767': '767',
       'Boeing 777': '777', 'A320': 'A320', 'A330': 'A330', 'A340': 'A340', 'A380': 'A380'}


def read(name):
    with tarfile.open(ANN) as t:
        s = t.extractfile(f'fgvc-aircraft-2013b/data/{name}.txt').read().decode()
    return [l.split(maxsplit=1) for l in s.splitlines() if l.strip()]


def fetch(key):
    path = OUT / f'{key}.jpg'
    if path.is_file():
        return 'have'
    if (OLD / path.name).is_file():
        shutil.copy2(OLD / path.name, path)
        return 'copied'
    for attempt in range(5):
        try:
            with urlopen(f'{BASE}/{path.name}', timeout=60) as r:
                data = r.read()
            if not data.startswith(b'\xff\xd8'):
                raise ValueError('not a jpeg')
            tmp = path.with_suffix('.part'); tmp.write_bytes(data); tmp.replace(path)
            return 'downloaded'
        except Exception:
            if attempt == 4:
                return 'failed'
            sleep(2 ** attempt)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    fam = {}
    for split in ('trainval', 'test'):
        for k, f in read(f'images_family_{split}'):
            if f in MAP:
                fam[k] = MAP[f]
    box = {k: list(map(int, v.split())) for k, v in read('images_box')}
    print('selected', len(fam), flush=True)
    with ThreadPoolExecutor(16) as pool:
        status = dict(zip(fam, pool.map(fetch, fam)))
    from collections import Counter
    print(Counter(status.values()), flush=True)
    rows = []
    for k, f in sorted(fam.items()):
        if status[k] == 'failed':
            continue
        with Image.open(OUT / f'{k}.jpg') as im:
            w, h = im.size
        x1, y1, x2, y2 = box[k]
        rows.append(dict(id=k, family=f, box=[x1 - 1, y1 - 1, x2, y2], width=w, height=h))
    MANIFEST.write_text(json.dumps(rows))
    print('manifest rows', len(rows), Counter(r['family'] for r in rows), flush=True)
