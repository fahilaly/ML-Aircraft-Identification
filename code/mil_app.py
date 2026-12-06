"""Point-and-click tester: choose a photo, see the aircraft boxed and named.
Start it by double-clicking "Aircraft Identifier.bat". Same frozen settings as the test."""
import sys, threading, numpy as np, torch, tkinter as tk
from tkinter import filedialog, ttk
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont, ImageTk
from mil_common import MIL, G80, crop
sys.path.insert(0, str(G80))
_argv, sys.argv = sys.argv, sys.argv[:1]
import train_cls as tc
sys.argv = _argv

MARGINS = (0, .06, .15)
G = Path('D:/ML-UQU/gpu80')
MODES = {
    'Military aircraft (103 types)': dict(finder=MIL / 'runs/find_s960/weights/best.pt', namers=[MIL / 'runs/namer_vitb336/best.pt'],
                                          det=.15, cls=.2, photos=MIL / 'test_photos/military'),
    'Civil aviation (11 airliner families)': dict(finder=G / 'runs/det_s960_v2/weights/best.pt',
                                                  namers=[G / 'runs/cls_vitb336_v3other/best.pt', G / 'runs/cls_vitb336_v4aug/final.pt'],
                                                  det=.15, cls=0.0, photos=MIL / 'test_photos/civilian'),
}
M = {}
TF = tc.T.Compose([tc.PadSquare(), tc.T.Resize((336, 336)), tc.T.ToTensor(), tc.T.Normalize(tc.MEAN, tc.STD)])
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_models(mode):
    """Each mode is its own frozen pipeline (own finder and namers); loaded once, on first use."""
    if mode in M: return M[mode]
    from ultralytics import YOLO
    c = MODES[mode]; nets = []; classes = None
    for f in c['namers']:
        k = torch.load(f, map_location='cpu', weights_only=False); classes = k['classes']
        n = tc.Net(len(classes)); n.load_state_dict(k['state']); nets.append(n.to(DEV).eval())
    M[mode] = dict(det=YOLO(str(c['finder'])), nets=nets, classes=classes, cfg=c)
    return M[mode]


def predict(path, mode):
    m = load_models(mode); c = m['cfg']; classes = m['classes']
    rgb = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    b = m['det'].predict(rgb, imgsz=960, conf=c['det'], iou=.6, max_det=50, device=0 if DEV == 'cuda' else 'cpu', verbose=False)[0].boxes
    boxes, found = b.xyxy.tolist(), []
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
            top = [t for t in np.argsort(-pp)[1:4] if classes[t] != 'other'][:2]; label = f'{len(found) + 1}. {classes[j]} {pp[j]:.0%}'
            found.append(label + '   (other guesses: ' + ', '.join(f'{classes[t]} {pp[t]:.0%}' for t in top) + ')')
            dr.rectangle(bx, outline=(0, 220, 0), width=w)
            tb = dr.textbbox((bx[0], max(0, bx[1] - font.size - 6)), label, font=font)
            dr.rectangle(tb, fill=(0, 220, 0)); dr.text(tb[:2], label, fill=(0, 0, 0), font=font)
    return rgb, found


class App:
    def __init__(self, root):
        self.root = root; root.title('Aircraft Identifier'); root.geometry('1100x800')
        top = ttk.Frame(root, padding=(8, 8, 8, 0)); top.pack(fill='x'); self.mode = tk.StringVar(value=list(MODES)[0])
        for m in MODES: ttk.Radiobutton(top, text=m, value=m, variable=self.mode, command=self.switch).pack(side='left', padx=(0, 16))
        bar = ttk.Frame(root, padding=8); bar.pack(fill='x')
        self.btn = ttk.Button(bar, text='Choose photo...', command=self.choose, state='disabled'); self.btn.pack(side='left')
        self.save = ttk.Button(bar, text='Save result...', command=self.save_as, state='disabled'); self.save.pack(side='left', padx=8)
        self.status = ttk.Label(bar, text='Loading the models, about 20 seconds...'); self.status.pack(side='left', padx=8)
        self.text = tk.Text(root, height=6, font=('Segoe UI', 11), state='disabled'); self.text.pack(fill='x', side='bottom', padx=8, pady=8)
        self.canvas = tk.Label(root, bg='#222'); self.canvas.pack(fill='both', expand=True, padx=8)
        self.img = None; root.bind('<Configure>', lambda e: self.show())
        self.switch()

    def switch(self):
        mode = self.mode.get(); self.btn.config(state='disabled')
        if mode not in M: self.status.config(text='Loading the models, about 20 seconds...')
        threading.Thread(target=self.boot, args=(mode,), daemon=True).start()

    def boot(self, mode):
        try: load_models(mode); msg = 'Ready. Choose a photo.'
        except Exception as e: msg = f'Could not load the models: {e}'
        self.root.after(0, lambda: (self.btn.config(state='normal'), self.status.config(text=msg)) if mode == self.mode.get() else None)

    def choose(self):
        mode = self.mode.get()
        f = filedialog.askopenfilename(initialdir=str(MODES[mode]['photos']), title='Choose a photo - ' + mode,
                                       filetypes=[('Photos', '*.jpg *.jpeg *.png *.webp *.bmp'), ('All files', '*.*')])
        if not f: return
        self.btn.config(state='disabled'); self.status.config(text=f'Working on {Path(f).name}...')
        threading.Thread(target=self.run, args=(f, mode), daemon=True).start()

    def run(self, f, mode):
        try: img, found = predict(f, mode); msg = '\n'.join(found) or 'No aircraft found in this photo.'
        except Exception as e: img, msg = None, f'Error: {e}'
        self.root.after(0, lambda: self.done(f, img, msg))

    def done(self, f, img, msg):
        self.img = img or self.img; self.show()
        self.text.config(state='normal'); self.text.delete('1.0', 'end'); self.text.insert('1.0', msg); self.text.config(state='disabled')
        self.btn.config(state='normal'); self.save.config(state='normal' if self.img else 'disabled'); self.status.config(text=Path(f).name + '   (the file name starts with the true type)' if 'test_photos' in f else Path(f).name)

    def show(self):
        if self.img is None: return
        w, h = max(200, self.canvas.winfo_width()), max(200, self.canvas.winfo_height())
        im = self.img.copy(); im.thumbnail((w, h)); self.tkimg = ImageTk.PhotoImage(im); self.canvas.config(image=self.tkimg)

    def save_as(self):
        f = filedialog.asksaveasfilename(defaultextension='.jpg', filetypes=[('JPEG', '*.jpg')])
        if f: self.img.save(f, quality=92)


if __name__ == '__main__':
    root = tk.Tk(); App(root); root.mainloop()
