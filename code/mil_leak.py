"""Crop-level leak check: every val and test ground-truth crop vs all training crops, pretrained DINOv2 ViT-B/14 (flip-max cosine).
Writes leak.json (similarity quantiles, flagged training images) and leak_pairs.png (top pairs to view). No model selection uses this."""
import sys, json, numpy as np, torch
from pathlib import Path
from PIL import Image, ImageDraw
from mil_common import MIL, G80, NAMES, split, load, crop
sys.path.insert(0, str(G80))
import train_cls as tc

import os
THR = float(os.environ.get('LEAK_THR', 0.93))

if __name__ == '__main__':
    bb = torch.hub.load(tc.REPO, 'dinov2_vitb14', source='local', pretrained=False)
    bb.load_state_dict(torch.load(tc.WEIGHTS, map_location='cpu')); bb = bb.cuda().eval()
    tf = tc.T.Compose([tc.PadSquare(), tc.T.Resize((224, 224)), tc.T.ToTensor(), tc.T.Normalize(tc.MEAN, tc.STD)])

    @torch.inference_mode()
    def emb(ims, flip=False):
        out = []
        for i in range(0, len(ims), 64):
            x = torch.stack([tf(m) for m in ims[i:i + 64]]).cuda(); x = x.flip(3) if flip else x
            with torch.autocast('cuda', dtype=torch.float16):
                out.append(torch.nn.functional.normalize(bb(x).float(), dim=1).half().cpu())
        return torch.cat(out)

    def emb_files(files):
        out = []
        for i in range(0, len(files), 2048):
            out.append(emb([Image.open(f).convert('RGB') for f in files[i:i + 2048]]))
            print('  embedded', i + 2048, '/', len(files), flush=True)
        return torch.cat(out)

    tr = sorted(str(p) for p in (MIL / 'namer/train').glob('*/*.jpg'))
    E = emb_files(tr).cuda()
    report = {'threshold': THR, 'train_crops': len(tr)}
    flagged, top = set(), []
    report['flagged_eval_images'] = {}
    for s in ('val', 'test'):
        items = []
        if s == 'val':
            for f in sorted((MIL / 'namer/val').glob('*/*.jpg')):
                items.append((str(f), f.parent.name, f.stem.rsplit('_', 1)[0]))
        else:
            for img in split('test'):
                rgb, truth = load(img)
                for c, b in truth:
                    if b[2] - b[0] >= 8 and b[3] - b[1] >= 8:
                        items.append((crop(rgb, b), NAMES[c], img.stem))
        best_v, best_j = [], []
        for i in range(0, len(items), 1024):
            chunk = [Image.open(x[0]).convert('RGB') if isinstance(x[0], str) else x[0] for x in items[i:i + 1024]]
            q1, q2 = emb(chunk).cuda(), emb(chunk, True).cuda()
            S = torch.maximum(q1 @ E.T, q2 @ E.T).float(); v, j = S.max(1)
            best_v += v.tolist(); best_j += j.tolist()
        v = np.array(best_v)
        report[s] = dict(crops=len(items), quantiles={q: round(float(np.quantile(v, q)), 3) for q in (.5, .9, .99, .999)},
                         at_or_above={t: int((v >= t).sum()) for t in (.9, .93, .95, .97)},
                         nearest_same_class=int(sum(Path(tr[j]).parent.name == x[1] for j, x in zip(best_j, items))))
        ev = set()
        for k in np.argsort(-v):
            if v[k] < THR: break
            flagged.add(Path(tr[best_j[k]]).stem.rsplit('_', 1)[0]); ev.add(items[k][2])
        report['flagged_eval_images'][s] = sorted(ev)
        top += [(float(v[k]), s, items[k], tr[best_j[k]]) for k in np.argsort(-v)[:15]]
        print(s, report[s], flush=True)
    report['flagged_train_images'] = sorted(flagged)
    (MIL / 'leak.json').write_text(json.dumps(report, indent=1))
    top.sort(key=lambda z: -z[0]); W = Image.new('RGB', (5 * 370, 6 * 125)); d = ImageDraw.Draw(W)
    for n, (v, s, x, f) in enumerate(top[:30]):
        X, Y = n % 5 * 370, n // 5 * 125
        a = Image.open(x[0]).convert('RGB') if isinstance(x[0], str) else x[0].copy()
        for c, im in enumerate((a, Image.open(f).convert('RGB'))):
            im.thumbnail((180, 102)); W.paste(im, (X + c * 184, Y + 18))
        d.text((X + 2, Y + 2), f'{v:.3f} {s} {x[1]} | {Path(f).parent.name}', fill='yellow')
    W.save(MIL / 'leak_pairs.png')
    print('flagged training images', len(flagged))
