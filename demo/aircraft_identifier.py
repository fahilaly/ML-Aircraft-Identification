"""Aircraft Identifier: choose a photo, see every aircraft boxed and named.

Two modes, each a frozen find-then-name pipeline from the project:
  military : YOLO11s finder + DINOv2 ViT-B/14 namer (103 military types and 11 airliner families)
  civil    : YOLO11s finder + two DINOv2 ViT-B/14 namers (11 airliner families, with an "other" class)

Run the window:        python aircraft_identifier.py
Run on one photo:      python aircraft_identifier.py --image photo.jpg --mode military --out result.jpg

The first run downloads the model files from Hugging Face into the "models" folder next to this script
(366 MB for military, 712 MB for civil) and the DINOv2 code from GitHub. Later runs work offline.
A GPU is used when PyTorch can see one; otherwise it runs on the CPU, more slowly.
"""
import argparse, sys, threading, urllib.request
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from PIL import Image, ImageOps, ImageDraw, ImageFont
from torchvision import transforms as T

HERE = Path(__file__).resolve().parent
MODELS = HERE / 'models'
HUB = 'https://huggingface.co/Fahilaly/ML-Aircraft-Identification/resolve/main/'
MODES = {
    'military': dict(title='Military aircraft (103 types)', finder='military/find_s960_best.pt',
                     namers=['military/namer_vitb336_best.pt'], det=0.15, cls=0.20),
    'civil': dict(title='Civil aviation (11 airliner families)', finder='civil/det_s960_v2_best.pt',
                  namers=['civil/cls_vitb336_v3other_best.pt', 'civil/cls_vitb336_v4aug_final.pt'], det=0.15, cls=0.0),
}
MARGINS = (0, 0.06, 0.15)                      # crop margins around each box
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
LOADED = {}


class PadSquare:
    def __call__(self, im):
        s = max(im.size)
        return ImageOps.pad(im, (s, s), color=(124, 116, 104))


TF = T.Compose([PadSquare(), T.Resize((336, 336)), T.ToTensor(), T.Normalize(MEAN, STD)])


class Namer(nn.Module):
    """DINOv2 ViT-B/14 backbone; [CLS] vector joined with the mean patch vector; one linear layer."""
    def __init__(self, n):
        super().__init__()
        self.bb = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', pretrained=False, trust_repo=True, verbose=False)
        self.head = nn.Linear(768 * 2, n)

    def forward(self, x):
        f = self.bb.forward_features(x)
        return self.head(torch.cat([f['x_norm_clstoken'], f['x_norm_patchtokens'].mean(1)], 1))


def fetch(rel, say=print):
    """Return the local path of a model file, downloading it once if needed."""
    dst = MODELS / rel
    if dst.exists(): return dst
    dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.with_suffix('.part')
    with urllib.request.urlopen(HUB + rel) as r, open(tmp, 'wb') as f:
        total = int(r.headers.get('Content-Length', 0)); done = 0
        while True:
            b = r.read(1 << 20)
            if not b: break
            f.write(b); done += len(b)
            say(f'Downloading {Path(rel).name}: {done >> 20} of {total >> 20} MB')
    tmp.rename(dst)
    return dst


def crop(rgb, box, margin):
    x1, y1, x2, y2 = box; mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    return rgb.crop((max(0, int(x1 - mx)), max(0, int(y1 - my)), min(rgb.width, int(x2 + mx)), min(rgb.height, int(y2 + my))))


def load(mode, say=print):
    if mode in LOADED: return LOADED[mode]
    from ultralytics import YOLO
    c = MODES[mode]; nets = []; classes = None
    finder = YOLO(str(fetch(c['finder'], say)))
    for rel in c['namers']:
        k = torch.load(fetch(rel, say), map_location='cpu', weights_only=False); classes = k['classes']
        say('Loading the namer...')
        n = Namer(len(classes)); n.load_state_dict(k['state']); nets.append(n.to(DEV).eval())
    LOADED[mode] = dict(finder=finder, nets=nets, classes=classes, cfg=c)
    return LOADED[mode]


def predict(path, mode, say=print):
    """Returns the annotated image and one text line per aircraft."""
    m = load(mode, say); c = m['cfg']; classes = m['classes']
    rgb = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    b = m['finder'].predict(rgb, imgsz=960, conf=c['det'], iou=0.6, max_det=50, device=0 if DEV == 'cuda' else 'cpu', verbose=False)[0].boxes
    boxes, lines = b.xyxy.tolist(), []
    if boxes:
        with torch.inference_mode():
            p = 0
            for mg in MARGINS:
                x = torch.stack([TF(crop(rgb, bx, mg)) for bx in boxes]).to(DEV)
                for n in m['nets']: p = p + (n(x).float().softmax(1) + n(x.flip(3)).float().softmax(1)) / 2
            p = (p / (len(MARGINS) * len(m['nets']))).cpu().numpy()
        dr = ImageDraw.Draw(rgb); w = max(3, rgb.width // 300)
        try: font = ImageFont.truetype('arial.ttf', max(16, rgb.width // 45))
        except OSError: font = ImageFont.load_default()
        for bx, pp in zip(boxes, p):
            j = int(pp.argmax())
            if classes[j] == 'other' or pp[j] < c['cls']: continue
            others = [t for t in np.argsort(-pp)[1:4] if classes[t] != 'other'][:2]
            label = f'{len(lines) + 1}. {classes[j]} {pp[j]:.0%}'
            lines.append(label + '   (other guesses: ' + ', '.join(f'{classes[t]} {pp[t]:.0%}' for t in others) + ')')
            dr.rectangle(bx, outline=(0, 220, 0), width=w)
            tb = dr.textbbox((bx[0], max(0, bx[1] - font.size - 6)), label, font=font)
            dr.rectangle(tb, fill=(0, 220, 0)); dr.text(tb[:2], label, fill=(0, 0, 0), font=font)
    return rgb, lines


def window():
    import tkinter as tk
    from tkinter import filedialog, ttk
    from PIL import ImageTk

    class App:
        def __init__(self, root):
            self.root = root; root.title('Aircraft Identifier'); root.geometry('1100x800')
            top = ttk.Frame(root, padding=(8, 8, 8, 0)); top.pack(fill='x'); self.mode = tk.StringVar(value='military')
            for k, c in MODES.items(): ttk.Radiobutton(top, text=c['title'], value=k, variable=self.mode, command=self.switch).pack(side='left', padx=(0, 16))
            bar = ttk.Frame(root, padding=8); bar.pack(fill='x')
            self.btn = ttk.Button(bar, text='Choose photo...', command=self.choose, state='disabled'); self.btn.pack(side='left')
            self.save = ttk.Button(bar, text='Save result...', command=self.save_as, state='disabled'); self.save.pack(side='left', padx=8)
            self.status = ttk.Label(bar, text=''); self.status.pack(side='left', padx=8)
            self.text = tk.Text(root, height=6, font=('Segoe UI', 11), state='disabled'); self.text.pack(fill='x', side='bottom', padx=8, pady=8)
            self.view = tk.Label(root, bg='#222'); self.view.pack(fill='both', expand=True, padx=8)
            self.img = None; root.bind('<Configure>', lambda e: self.show()); self.switch()

        def say(self, msg): self.root.after(0, lambda: self.status.config(text=msg))

        def switch(self):
            mode = self.mode.get(); self.btn.config(state='disabled')
            if mode not in LOADED: self.status.config(text='Loading the models (the first run downloads them)...')
            threading.Thread(target=self.boot, args=(mode,), daemon=True).start()

        def boot(self, mode):
            try: load(mode, self.say); msg = f'Ready ({"GPU" if DEV == "cuda" else "CPU"}). Choose a photo.'
            except Exception as e: msg = f'Could not load the models: {e}'
            self.root.after(0, lambda: (self.btn.config(state='normal'), self.status.config(text=msg)) if mode == self.mode.get() else None)

        def choose(self):
            mode = self.mode.get(); start = HERE / 'sample_photos'
            f = filedialog.askopenfilename(initialdir=str(start) if start.exists() else None, title='Choose a photo',
                                           filetypes=[('Photos', '*.jpg *.jpeg *.png *.webp *.bmp'), ('All files', '*.*')])
            if not f: return
            self.btn.config(state='disabled'); self.status.config(text=f'Working on {Path(f).name}...')
            threading.Thread(target=self.run, args=(f, mode), daemon=True).start()

        def run(self, f, mode):
            try: img, lines = predict(f, mode, self.say); msg = '\n'.join(lines) or 'No aircraft found in this photo.'
            except Exception as e: img, msg = None, f'Error: {e}'
            self.root.after(0, lambda: self.done(f, img, msg))

        def done(self, f, img, msg):
            self.img = img or self.img; self.show()
            self.text.config(state='normal'); self.text.delete('1.0', 'end'); self.text.insert('1.0', msg); self.text.config(state='disabled')
            self.btn.config(state='normal'); self.save.config(state='normal' if self.img else 'disabled'); self.status.config(text=Path(f).name)

        def show(self):
            if self.img is None: return
            w, h = max(200, self.view.winfo_width()), max(200, self.view.winfo_height())
            im = self.img.copy(); im.thumbnail((w, h)); self.tkimg = ImageTk.PhotoImage(im); self.view.config(image=self.tkimg)

        def save_as(self):
            f = filedialog.asksaveasfilename(defaultextension='.jpg', filetypes=[('JPEG', '*.jpg')])
            if f: self.img.save(f, quality=92)

    root = tk.Tk(); App(root); root.mainloop()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Find and name aircraft in a photo.')
    ap.add_argument('--image', help='photo to process without opening the window')
    ap.add_argument('--mode', choices=list(MODES), default='military')
    ap.add_argument('--out', help='where to save the annotated photo (default: <name>_result.jpg)')
    a = ap.parse_args()
    if a.image:
        last = ['']
        def say(msg):
            if msg.split(':')[0] != last[0].split(':')[0] or msg.endswith(' MB') and int(msg.split(' of ')[0].split()[-1]) % 50 == 0: print(msg, flush=True)
            last[0] = msg
        img, lines = predict(a.image, a.mode, say)
        out = Path(a.out) if a.out else Path(a.image).with_name(Path(a.image).stem + '_result.jpg'); img.save(out, quality=92)
        print('\n'.join(lines) or 'No aircraft found in this photo.'); print('Saved', out)
    else:
        window()
