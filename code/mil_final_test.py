"""FROZEN one-time test scoring of the military two-stage system (settings chosen on validation only, 2026-12-06).
Writes frozen.json (settings + weight hashes) before touching test, refuses to run twice, then scores:
 - two-stage system at the pre-registered operating points
 - single-stage YOLO11s baseline at its pre-registered cutoffs (from eval_baseline.py --test cache)
 - both on all test photos and on test photos without a near-twin in training (leak.json, threshold 0.93)."""
import sys, json, pickle, hashlib, msvcrt, numpy as np, torch
from pathlib import Path
from mil_common import MIL, G80, NAMES, split, load, crop
sys.path.insert(0, str(G80))
_argv, sys.argv = sys.argv, sys.argv[:1]  # train_cls reads sys.argv at import
import train_cls as tc
sys.argv = _argv
from mil_score import score

FINDER = MIL / 'runs/find_s960/weights/best.pt'
NAMER = MIL / 'runs/namer_vitb336/best.pt'
MARGINS = (0, .06, .15)
POINTS = {'main (det .15, cls .2)': (.15, .2), 'high precision (det .40, cls .2)': (.40, .2), 'max recall (det .05, cls 0)': (.05, 0)}
BASE_CUTS = (.30, .50)
OUT = MIL / 'results_test'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    if (OUT / 'test_results.json').exists(): sys.exit('test already scored once; refusing to rerun')
    frozen = dict(finder=str(FINDER), finder_sha256=sha(FINDER), namer=str(NAMER), namer_sha256=sha(NAMER), margins=MARGINS,
                  points=POINTS, baseline_cutoffs=BASE_CUTS, rule='correct type and IoU >= .5, one-to-one, highest score first',
                  chosen_on='validation only (sweep_two_stage_val.json)')
    (OUT / 'frozen.json').write_text(json.dumps(frozen, indent=1))
    lock = open('D:/ML-UQU/gpu80/gpu.lock', 'w'); msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    from ultralytics import YOLO
    det = YOLO(str(FINDER))
    k = torch.load(NAMER, map_location='cpu', weights_only=False); classes = k['classes']
    net = tc.Net(len(classes)); net.load_state_dict(k['state']); net = net.cuda().eval()
    to_names = np.array([NAMES.index(c) if c in NAMES else -1 for c in classes])
    tf = tc.T.Compose([tc.PadSquare(), tc.T.Resize((336, 336)), tc.T.ToTensor(), tc.T.Normalize(tc.MEAN, tc.STD)])

    @torch.inference_mode()
    def probs(rgb, boxes, m):
        q = []
        for i in range(0, len(boxes), 16):
            x = torch.stack([tf(crop(rgb, bx, m)) for bx in boxes[i:i + 16]]).cuda()
            with torch.autocast('cuda', dtype=torch.float16):
                q.append(((net(x).float().softmax(1) + net(x.flip(3)).float().softmax(1)) / 2).cpu())
        return torch.cat(q).numpy()

    data, files = [], []
    for n, img in enumerate(split('test')):
        rgb, truth = load(img)
        b = det.predict(rgb, imgsz=960, conf=.03, iou=.6, max_det=50, device=0, verbose=False)[0].boxes
        boxes, conf = b.xyxy.tolist(), b.conf.tolist(); preds = []
        if boxes:
            p = sum(probs(rgb, boxes, m) for m in MARGINS) / len(MARGINS); j = p.argmax(1)
            preds = [dict(box=bx, family=int(to_names[jj]), det=float(s), cls=float(pp[jj]), score=float(s * pp[jj]))
                     for bx, s, jj, pp in zip(boxes, conf, j, p) if to_names[jj] >= 0]
        data.append((truth, preds)); files.append(img.name)
        if n % 300 == 0: print(n, flush=True)
    (OUT / 'test_predictions.pkl').write_bytes(pickle.dumps(dict(files=files, data=data, frozen=frozen)))

    flagged = set(json.loads((MIL / 'leak.json').read_text())['flagged_eval_images']['test'])
    clean = [i for i, f in enumerate(files) if f.rsplit('.', 1)[0] not in flagged and f not in flagged]
    subsets = {'all': list(range(len(files))), 'no_near_twin': clean}
    res = dict(frozen=frozen, n_images={k: len(v) for k, v in subsets.items()}, two_stage={}, baseline={})
    for name, (dm, cm) in POINTS.items():
        res['two_stage'][name] = {s: score([data[i] for i in idx], lambda p: p['det'] >= dm and p['cls'] >= cm) for s, idx in subsets.items()}
    bc = MIL / 'cache/baseline_test.pkl'
    if bc.exists():
        B = pickle.loads(bc.read_bytes())
        bdata = B['data'] if isinstance(B, dict) and 'data' in B else B
        bfiles = B.get('files') if isinstance(B, dict) else None
        for c in BASE_CUTS:
            res['baseline'][f'cutoff {c}'] = {s: score([bdata[i] for i in idx], lambda p: p['score'] >= c) for s, idx in subsets.items()} \
                if bfiles is None or list(bfiles) == files else 'file order mismatch'
    (OUT / 'test_results.json').write_text(json.dumps(res, indent=1))
    for name, v in res['two_stage'].items(): print(name, {s: v[s]['military'] for s in v})
    for name, v in res['baseline'].items(): print('baseline', name, v if isinstance(v, str) else {s: v[s]['military'] for s in v})
