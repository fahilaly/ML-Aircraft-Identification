"""Two-stage predictions on a split, cached for sweeps: finder boxes (conf >= .03) and namer class probabilities
for crop margins 0/.06/.15 (flip-averaged, averaged over the given namers).
usage: mil_dev_cache.py <finder.pt> <out.pkl> <namer.pt> [namer2.pt ...] [--split val]"""
import sys, pickle, msvcrt, numpy as np, torch
from pathlib import Path
from ultralytics import YOLO
from mil_common import MIL, G80, NAMES, split, load, crop
sys.path.insert(0, str(G80))
_argv, sys.argv = sys.argv, sys.argv[:1]  # train_cls reads sys.argv at import
import train_cls as tc
sys.argv = _argv

MARGINS = (0, .06, .15)

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    S = sys.argv[sys.argv.index('--split') + 1] if '--split' in sys.argv else 'val'
    if S == 'test': sys.exit('test is scored only by the frozen script')
    finder, out, namers = args[0], Path(args[1]), [a for a in args[2:] if a not in ('val', 'train')]
    lock = open('D:/ML-UQU/gpu80/gpu.lock', 'w'); msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    det = YOLO(finder); nets, classes = [], None
    for c in namers:
        k = torch.load(c, map_location='cpu', weights_only=False)
        assert classes in (None, k['classes']); classes = k['classes']
        n = tc.Net(len(classes)); n.load_state_dict(k['state']); nets.append(n.cuda().eval())
    to_names = np.array([NAMES.index(c) if c in NAMES else -1 for c in classes])  # -1 = reject class
    tf = tc.T.Compose([tc.PadSquare(), tc.T.Resize((336, 336)), tc.T.ToTensor(), tc.T.Normalize(tc.MEAN, tc.STD)])

    @torch.inference_mode()
    def probs(rgb, boxes, m):
        q = []
        for i in range(0, len(boxes), 16):
            x = torch.stack([tf(crop(rgb, bx, m)) for bx in boxes[i:i + 16]]).cuda()
            with torch.autocast('cuda', dtype=torch.float16):
                q.append(sum((n(x).float().softmax(1) + n(x.flip(3)).float().softmax(1)) / 2 for n in nets).cpu() / len(nets))
        return torch.cat(q).numpy().astype(np.float16)

    data = []
    for k, img in enumerate(split(S)):
        rgb, truth = load(img)
        b = det.predict(rgb, imgsz=960, conf=.03, iou=.6, max_det=50, device=0, verbose=False)[0].boxes
        boxes, conf = b.xyxy.tolist(), b.conf.tolist()
        P = {m: probs(rgb, boxes, m) for m in MARGINS} if boxes else {}
        data.append(dict(file=img.name, truth=truth, boxes=boxes, det=conf, probs=P))
        if k % 500 == 0: print(k, flush=True)
    out.write_bytes(pickle.dumps(dict(finder=finder, namers=namers, classes=classes, to_names=to_names, split=S, data=data)))
    print('saved', out)
