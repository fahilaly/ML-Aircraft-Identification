"""Prepare a version-pinned aircraft dataset without putting images in Git.

The pilot is a timing/data-pipeline experiment, not final project evaluation.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import random
import re
import threading
import time

import cv2
import numpy as np
from PIL import Image
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import yaml

REPOSITORY = 'a2015003713/military-aircraft-detection-dataset'
REVISION = '0cb9ddd0c66336d1eef068b3a4c8ca0728349f8b'
BASE = f'https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/'
ROOT = Path('/home/ml/data/military-aircraft')
LOCAL = threading.local()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def session():
    if not hasattr(LOCAL, 'session'):
        value = requests.Session()
        retry = Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        value.mount('https://', HTTPAdapter(max_retries=retry))
        LOCAL.session = value
    return LOCAL.session


def fetch(path):
    response = session().get(BASE + path, timeout=(20, 90))
    response.raise_for_status()
    return response.content


def metadata():
    source = ROOT / 'source'
    source.mkdir(parents=True, exist_ok=True)
    documents = {}
    digests = {}
    for split in ['train', 'val', 'test']:
        target = source / f'{split}.json'
        if not target.exists():
            target.write_bytes(fetch(f'annotations/coco/{split}.json'))
        payload = target.read_bytes()
        documents[split] = json.loads(payload)
        digests[split] = hashlib.sha256(payload).hexdigest()
    readme = source / 'README.md'
    if not readme.exists():
        readme.write_bytes(fetch('README.md'))
    write_json(source / 'provenance.json', {
        'original_source': 'https://www.kaggle.com/datasets/a2015003713/militaryaircraftdetectiondataset',
        'download_source': f'https://huggingface.co/datasets/{REPOSITORY}',
        'revision': REVISION, 'annotation_sha256': digests,
        'license': 'No license declaration found in the mirror card, files, or COCO metadata. Original usage conditions remain unverified.',
        'redistribution': 'Images are local only; do not include dataset images in the Git repository or submission archive.',
    })
    return documents


def audit_annotations(documents):
    categories = sorted(documents['train']['categories'], key=lambda c: c['id'])
    mapping = {c['id']: i for i, c in enumerate(categories)}
    names = [c['name'] for c in categories]
    result = {'revision': REVISION, 'classes': len(names), 'splits': {}, 'filename_overlap': {}}
    indexed = {}
    file_sets = {}
    for split, document in documents.items():
        if sorted(document['categories'], key=lambda c: c['id']) != categories:
            raise RuntimeError(f'Category mapping differs in {split}')
        images = {item['id']: item for item in document['images']}
        if len(images) != len(document['images']):
            raise RuntimeError(f'Duplicate image ids in {split}')
        boxes = defaultdict(list)
        counts = Counter()
        clipped = rejected = 0
        for box in document['annotations']:
            image = images[box['image_id']]
            class_id = mapping[box['category_id']]
            x, y, w, h = box['bbox']
            if not all(np.isfinite(v) for v in [x, y, w, h]) or w <= 0 or h <= 0:
                rejected += 1
                continue
            x1, y1 = max(0., x), max(0., y)
            x2, y2 = min(float(image['width']), x+w), min(float(image['height']), y+h)
            if x2 <= x1 or y2 <= y1:
                rejected += 1
                continue
            if (x1, y1, x2, y2) != (x, y, x+w, y+h):
                clipped += 1
            boxes[box['image_id']].append((class_id, x1, y1, x2, y2))
            counts[class_id] += 1
        files = [image['file_name'] for image in images.values()]
        if len(set(files)) != len(files):
            raise RuntimeError(f'Duplicate filenames within {split}')
        file_sets[split] = set(files)
        missing = [names[i] for i in range(len(names)) if not counts[i]]
        result['splits'][split] = {
            'images': len(images), 'source_boxes': len(document['annotations']),
            'valid_boxes': sum(counts.values()), 'clipped_boxes': clipped,
            'rejected_boxes': rejected, 'classes_with_boxes': len(counts),
            'classes_without_boxes': missing,
            'class_box_counts': {names[i]: counts[i] for i in range(len(names))},
        }
        indexed[split] = (images, boxes)
    for left, right in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        overlap = sorted(file_sets[left] & file_sets[right])
        result['filename_overlap'][f'{left}/{right}'] = len(overlap)
        if overlap:
            raise RuntimeError(f'Filenames overlap across {left} and {right}')
    write_json(ROOT / 'annotation_audit.json', result)
    return indexed, names


def choose(images, boxes, limit, seed):
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for image_id in sorted(images):
        for category in {b[0] for b in boxes[image_id]}:
            by_class[category].append(image_id)
    selected = set()
    for category in sorted(by_class):
        candidates = by_class[category][:]
        rng.shuffle(candidates)
        if not any(i in selected for i in candidates):
            selected.add(candidates[0])
    if len(selected) > limit:
        raise ValueError('Requested subset is too small for class coverage')
    remainder = sorted(set(images) - selected)
    rng.shuffle(remainder)
    selected.update(remainder[:max(0, limit-len(selected))])
    return sorted(selected)


def get_image(split, image, boxes):
    name = image['file_name']
    if not re.fullmatch(r'[0-9a-f]{32}\.jpg', name):
        raise ValueError(f'Unexpected image filename: {name}')
    target = ROOT / 'dataset' / 'images' / split / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        payload = fetch(f'images/{name[0]}/{name}')
    else:
        payload = target.read_bytes()
    with Image.open(BytesIO(payload)) as picture:
        picture.load()
        if picture.size != (image['width'], image['height']):
            raise RuntimeError(f'COCO dimensions differ from image dimensions: {split}/{name}')
        small = np.asarray(picture.convert('L').resize((32, 32)), dtype=np.float32)
    dct = cv2.dct(small)[:8, :8].reshape(-1)[1:]
    bits = dct > np.median(dct)
    perceptual = sum(int(v) << i for i, v in enumerate(bits))
    if not target.exists():
        temp = target.with_suffix('.jpg.part')
        temp.write_bytes(payload)
        temp.replace(target)
    lines = []
    width, height = image['width'], image['height']
    for category, x1, y1, x2, y2 in boxes:
        lines.append(f'{category} {(x1+x2)/(2*width):.9f} {(y1+y2)/(2*height):.9f} {(x2-x1)/width:.9f} {(y2-y1)/height:.9f}')
    label = ROOT / 'dataset' / 'labels' / split / name.replace('.jpg', '.txt')
    label.parent.mkdir(parents=True, exist_ok=True)
    label.write_text('\n'.join(lines) + ('\n' if lines else ''))
    return {
        'split': split, 'file': name, 'sha256': hashlib.sha256(payload).hexdigest(),
        'phash': f'{perceptual:016x}', 'width': width, 'height': height,
        'bytes': len(payload), 'boxes': len(boxes),
    }


def check_downloaded(records, output, fail_on_exact=True):
    hashes = defaultdict(list)
    for item in records:
        hashes[item['sha256']].append(item)
    exact = [[(i['split'], i['file']) for i in group] for group in hashes.values()
             if len({i['split'] for i in group}) > 1]
    candidates = []
    # A BK-tree searches 63-bit perceptual hashes without a quadratic all-pairs scan.
    tree = None
    def add(item):
        nonlocal tree
        value = int(item['phash'], 16)
        if tree is None:
            tree = [value, [item], {}]
            return
        node = tree
        while True:
            distance = (value ^ node[0]).bit_count()
            if distance == 0:
                node[1].append(item)
                return
            if distance not in node[2]:
                node[2][distance] = [value, [item], {}]
                return
            node = node[2][distance]
    def query(item):
        value = int(item['phash'], 16)
        stack = [tree] if tree else []
        while stack:
            node = stack.pop()
            distance = (value ^ node[0]).bit_count()
            if distance <= 4:
                for previous in node[1]:
                    candidates.append({'left_split': previous['split'], 'left': previous['file'],
                                       'right_split': item['split'], 'right': item['file'], 'distance': distance})
            stack.extend(child for edge, child in node[2].items() if distance-4 <= edge <= distance+4)
    for split in ['train', 'val', 'test']:
        group = [r for r in records if r['split'] == split]
        for item in group:
            query(item)
        for item in group:
            add(item)
    report = {'images_decoded': len(records), 'exact_cross_split_duplicates': exact,
              'near_duplicate_candidates': candidates,
              'note': 'Perceptual similarity is a candidate check, not proof of duplicate content or a complete leakage audit.'}
    write_json(output, report)
    if exact and fail_on_exact:
        raise RuntimeError('Exact duplicate content crosses dataset splits')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['pilot', 'full'], default='pilot')
    parser.add_argument('--train-limit', type=int, default=1024)
    parser.add_argument('--val-limit', type=int, default=256)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = ROOT / f'.{args.mode}.lock'
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    try:
        indexed, names = audit_annotations(metadata())
        chosen = {}
        for split in (['train', 'val'] if args.mode == 'pilot' else ['train', 'val', 'test']):
            images, boxes = indexed[split]
            limit = args.train_limit if split == 'train' else args.val_limit
            chosen[split] = choose(images, boxes, limit, 42 if split == 'train' else 43) if args.mode == 'pilot' else sorted(images)
        write_json(ROOT / f'{args.mode}_selection.json', {'seed': 42, 'revision': REVISION, 'image_ids': chosen})
        jobs = [(split, indexed[split][0][i], indexed[split][1][i]) for split, ids in chosen.items() for i in ids]
        records, failures = [], []
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(get_image, *job): job for job in jobs}
            for future in as_completed(futures):
                try:
                    records.append(future.result())
                except Exception as error:
                    split, image, _ = futures[future]
                    failures.append({'split': split, 'file': image['file_name'], 'error': str(error)[:300]})
                    write_json(ROOT / f'{args.mode}_download_failures.json', failures)
                finished = len(records)+len(failures)
                if finished % 50 == 0 or finished == len(jobs):
                    progress = {'mode': args.mode, 'downloaded': len(records), 'failed': len(failures), 'total': len(jobs),
                                'elapsed_seconds': round(time.monotonic()-started, 1)}
                    write_json(ROOT / f'{args.mode}_progress.json', progress)
                    print(json.dumps(progress), flush=True)
        records.sort(key=lambda r: (r['split'], r['file']))
        write_json(ROOT / f'{args.mode}_image_manifest.json', records)
        if failures:
            raise RuntimeError(f'{len(failures)} images failed download or validation. See the failure record before training.')
        check_downloaded(records, ROOT / f'{args.mode}_image_audit.json')
        config = {'path': str(ROOT / 'dataset'), 'names': names}
        for split, ids in chosen.items():
            listing = ROOT / 'dataset' / f'{args.mode}_{split}.txt'
            listing.write_text(''.join(str(ROOT/'dataset'/'images'/split/indexed[split][0][i]['file_name'])+'\n' for i in ids))
            config[split] = str(listing)
        config_path = ROOT / 'dataset' / f'{args.mode}.yaml'
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        print(json.dumps({'status': 'ready', 'config': str(config_path), 'images': len(records)}), flush=True)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
