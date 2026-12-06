"""Try the two-stage system on your own photos.
usage: mil_predict.py <photo or folder> [more ...]      -> annotated copies in D:/ML-UQU/military/try_out/
Same frozen settings as the test: finder 960 px, det >= .15, namer 3 margins + flip, cls >= .2."""
import sys, numpy as np, torch
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont
from mil_common import MIL, G80, crop
sys.path.insert(0, str(G80))
_argv, sys.argv = sys.argv, sys.argv[:1]
import train_cls as tc
sys.argv = _argv
from ultralytics import YOLO

DM, CM, MARGINS = .15, .2, (0, .06, .15)
EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}

if __name__ == '__main__':
    files = []
    for a in sys.argv[1:]:
        p = Path(a); files += sorted(q for q in p.rglob('*') if q.suffix.lower() in EXT) if p.is_dir() else [p]
    if not files: sys.exit(__doc__)
    out = MIL / 'try_out'; out.mkdir(exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    det = YOLO(str(MIL / 'runs/find_s960/weights/best.pt'))
    k = torch.load(MIL / 'runs/namer_vitb336/best.pt', map_location='cpu', weights_only=False); classes = k['classes']
    net = tc.Net(len(classes)); net.load_state_dict(k['state']); net = net.to(dev).eval()
    tf = tc.T.Compose([tc.PadSquare(), tc.T.Resize((336, 336)), tc.T.ToTensor(), tc.T.Normalize(tc.MEAN, tc.STD)])
    for f in files:
        rgb = ImageOps.exif_transpose(Image.open(f)).convert('RGB')
        b = det.predict(rgb, imgsz=960, conf=DM, iou=.6, max_det=50, device=0 if dev == 'cuda' else 'cpu', verbose=False)[0].boxes
        boxes, conf = b.xyxy.tolist(), b.conf.tolist(); found = []
        if boxes:
            with torch.inference_mode():
                p = 0
                for m in MARGINS:
                    x = torch.stack([tf(crop(rgb, bx, m)) for bx in boxes]).to(dev)
                    p = p + (net(x).float().softmax(1) + net(x.flip(3)).float().softmax(1)) / 2
                p = (p / len(MARGINS)).cpu().numpy()
            dr = ImageDraw.Draw(rgb); w = max(3, rgb.width // 300)
            try: font = ImageFont.truetype('arial.ttf', max(16, rgb.width // 50))
            except OSError: font = ImageFont.load_default()
            for bx, s, pp in zip(boxes, conf, p):
                j = int(pp.argmax())
                if pp[j] < CM: continue
                top = np.argsort(-pp)[:3]; label = f'{classes[j]} {pp[j]:.0%}'
                found.append(label + ' (then ' + ', '.join(f'{classes[t]} {pp[t]:.0%}' for t in top[1:]) + ')')
                dr.rectangle(bx, outline=(0, 220, 0), width=w)
                tb = dr.textbbox((bx[0], max(0, bx[1] - font.size - 6)), label, font=font)
                dr.rectangle(tb, fill=(0, 220, 0)); dr.text(tb[:2], label, fill=(0, 0, 0), font=font)
        rgb.save(out / (f.stem + '_pred.jpg'), quality=90)
        print(f.name, '->', found or 'no aircraft found', flush=True)
    print('annotated photos saved in', out)
