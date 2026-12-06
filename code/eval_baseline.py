"""Baseline: the single-stage YOLO11s (114 classes, 640 px, 100-epoch run) on validation, scored with mil_score.
Caches raw predictions (conf >= .01) to cache/baseline_<split>.pkl, then sweeps the confidence cutoff.
usage: eval_baseline.py [weights] [split=val]"""
import sys, json, pickle, msvcrt
from pathlib import Path
from ultralytics import YOLO
from mil_common import MIL, split, load
from mil_score import score

W = sys.argv[1] if len(sys.argv) > 1 else str(MIL / 'runs/development_yolo11s_long100_640_seed42/weights/best.pt')
S = sys.argv[2] if len(sys.argv) > 2 else 'val'

if __name__ == '__main__':
    lock = open('D:/ML-UQU/gpu80/gpu.lock', 'w'); msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    assert S != 'test' or '--test' in sys.argv, 'test split needs --test'
    (MIL / 'cache').mkdir(exist_ok=True); cp = MIL / f'cache/baseline_{S}.pkl'
    if cp.exists():
        data = pickle.loads(cp.read_bytes())
    else:
        m = YOLO(W); data = []
        for k, img in enumerate(split(S)):
            rgb, truth = load(img)
            b = m.predict(rgb, imgsz=640, conf=.01, iou=.7, max_det=100, device=0, verbose=False)[0].boxes
            preds = [dict(box=x, family=int(c), det=float(d), cls=1.0, score=float(d)) for x, c, d in zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist())]
            data.append((truth, preds))
            if k % 500 == 0: print(k, flush=True)
        cp.write_bytes(pickle.dumps(data))
    res = {c: score(data, lambda p, c=c: p['det'] >= c) for c in (.05, .1, .15, .2, .25, .3, .4, .5)}
    for c, r in res.items(): print(c, r['military'])
    (MIL / f'baseline_{S}.json').write_text(json.dumps(dict(weights=W, split=S, sweep=res), indent=1))
