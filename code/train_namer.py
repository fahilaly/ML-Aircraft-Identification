"""Step 3: full fine-tune of DINOv2 ViT-B/14 as an 11-family classifier on GPU crops.
usage: train_cls.py [size=336] [epochs=15] [name=cls_vitb336]"""
import os, sys, json, math, random, time, msvcrt
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms as T
from PIL import Image, ImageOps

SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 336
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 15
NAME = sys.argv[3] if len(sys.argv) > 3 else f'cls_vitb{SIZE}'
DATA = Path(os.environ.get('CLS_DATA', 'D:/ML-UQU/military/namer'))
OUT = Path('D:/ML-UQU/military/runs') / NAME
REPO = 'D:/ML-UQU/amd/family-finish-dinov2'
WEIGHTS = 'D:/ML-UQU/amd/family-finish-cpu/dinov2_vitb14_pretrain.pth'
torch.manual_seed(42); random.seed(42); np.random.seed(42)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class PadSquare:
    def __call__(self, im):
        s = max(im.size)
        return ImageOps.pad(im, (s, s), color=(124, 116, 104))


class LowRes:
    """Simulate small / grainy aircraft."""
    def __call__(self, im):
        n = random.randint(40, 160); k = n / max(im.size)
        return im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.Resampling.BILINEAR).resize(im.size, Image.Resampling.BICUBIC) if k < 1 else im


FILL = (124, 116, 104)
train_tf = T.Compose([T.RandomApply([LowRes()], p=.2), T.RandomApply([T.RandomRotation(180, expand=True, fill=FILL)], p=.3),
                      T.RandomApply([T.RandomResizedCrop((384, 384), scale=(.35, 1.), ratio=(.6, 1.8))], p=.2),
                      PadSquare(), T.RandomResizedCrop(SIZE, scale=(0.6, 1.0), ratio=(0.85, 1.18)),
                      T.RandomHorizontalFlip(), T.RandomApply([T.ColorJitter(.4, .4, .3, .05)], p=.8),
                      T.RandomRotation(8, fill=FILL), T.RandomGrayscale(.15), T.RandomApply([T.GaussianBlur(7, (.3, 2.5))], p=.15),
                      T.ToTensor(), T.Normalize(MEAN, STD), T.RandomErasing(.15, scale=(.02, .15))])
eval_tf = T.Compose([PadSquare(), T.Resize((SIZE, SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])


class Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.bb = torch.hub.load(REPO, 'dinov2_vitb14', source='local', pretrained=False)
        self.bb.load_state_dict(torch.load(WEIGHTS, map_location='cpu'))
        self.head = nn.Linear(768 * 2, n)

    def forward(self, x):
        f = self.bb.forward_features(x)
        cls, patches = f['x_norm_clstoken'], f['x_norm_patchtokens'].mean(1)
        return self.head(torch.cat([cls, patches], 1))


def param_groups(model, base=4e-5, head=1e-3, decay=0.75):
    blocks = len(model.bb.blocks); groups = []
    for n, p in model.named_parameters():
        if n.startswith('head'):
            lr = head
        elif '.blocks.' in n:
            lr = base * decay ** (blocks - 1 - int(n.split('.blocks.')[1].split('.')[0]))
        else:
            lr = base * decay ** blocks
        groups.append(dict(params=[p], lr=lr, weight_decay=0.0 if p.ndim == 1 else 0.05))
    return groups


@torch.inference_mode()
def evaluate(model, loader):
    model.eval(); P, Y = [], []
    for x, y in loader:
        x = x.cuda(non_blocking=True)
        with torch.autocast('cuda', dtype=torch.float16):
            p = model(x).float().softmax(1) + model(torch.flip(x, [3])).float().softmax(1)
        P.append(p.cpu()); Y.append(y)
    P, Y = torch.cat(P), torch.cat(Y)
    return (P.argmax(1) == Y).float().mean().item(), P, Y


def atomic_save(obj, path):
    """Write to a temp file, flush to disk, verify it loads, then swap. The previous copy is kept as .prev."""
    path = Path(path); tmp = path.with_name(path.name + '.tmp'); prev = path.with_name(path.name + '.prev')
    with open(tmp, 'wb') as f:
        torch.save(obj, f); f.flush(); os.fsync(f.fileno())
    torch.load(tmp, map_location='cpu', weights_only=False)
    if path.exists(): os.replace(path, prev)
    os.replace(tmp, path)


def atomic_text(text, path):
    tmp = Path(str(path) + '.tmp')
    with open(tmp, 'w') as f:
        f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def load_last():
    for p in (OUT / 'last.pt', OUT / 'last.pt.prev'):
        try:
            if p.exists(): return torch.load(p, map_location='cpu', weights_only=False), p.name
        except Exception as e:
            print('unreadable save point', p.name, type(e).__name__, flush=True)
    return None, None


if __name__ == '__main__':
    STOP_AFTER = int(os.environ.get('STOP_AFTER_BATCHES', 0))  # test hook: hard-kill after N batches
    done = 0
    OUT.mkdir(parents=True, exist_ok=True)
    lock = open('D:/ML-UQU/gpu80/gpu.lock', 'w'); msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)  # one GPU job at a time
    BS, SAVE_EVERY = 24, 50
    excluded = {f'{s}_' for s in json.loads((Path('D:/ML-UQU/military/leak.json')).read_text())['flagged_train_images']}
    tr = datasets.ImageFolder(DATA / 'train', train_tf, is_valid_file=lambda p: p.endswith('.jpg') and Path(p).name.rsplit('_', 1)[0] + '_' not in excluded)
    va = datasets.ImageFolder(DATA / 'val', eval_tf)
    assert tr.classes == va.classes
    cnt = np.bincount(tr.targets); w = torch.tensor((1 / np.sqrt(cnt))[tr.targets], dtype=torch.double)
    nb = len(tr) // BS; print('train', len(tr), dict(zip(tr.classes, cnt.tolist())), 'val', len(va), 'batches', nb, flush=True)
    vl = DataLoader(va, 48, num_workers=4, pin_memory=True)
    model = Net(len(tr.classes)).cuda()
    opt = torch.optim.AdamW(param_groups(model))
    for g in opt.param_groups: g['base_lr'] = g['lr']
    steps, warm = EPOCHS * nb, nb
    scaler = torch.amp.GradScaler('cuda')
    ep0 = b0 = 0; best = 0.0; hist = []; tot = 0.0
    ck, src = load_last()
    if ck:
        assert ck['n_train'] == len(tr) and ck['epochs'] == EPOCHS, 'save point belongs to a different setup'
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); scaler.load_state_dict(ck['scaler'])
        ep0, b0, best, hist, tot = ck['epoch'], ck['batch'], ck['best'], ck['hist'], ck['tot']
        print(f'RESUMED from {src}: epoch {ep0 + 1}, batch {b0}/{nb}', flush=True)
        del ck

    def save_point(epoch, batch):
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), epoch=epoch, batch=batch,
                         best=best, hist=hist, tot=tot, n_train=len(tr), epochs=EPOCHS), OUT / 'last.pt')

    for ep in range(ep0, EPOCHS):
        g_ = torch.Generator().manual_seed(1000 + ep)
        order = torch.multinomial(w, nb * BS, replacement=True, generator=g_).tolist()[b0 * BS:]
        torch.manual_seed(42 + ep * 10000 + b0); random.seed(42 + ep * 10000 + b0)
        tl = DataLoader(tr, BS, sampler=order, num_workers=8, pin_memory=True)
        model.train(); t0 = time.time()
        for b, (x, y) in enumerate(tl, start=b0):
            step = ep * nb + b
            f = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / (steps - warm)))
            for g in opt.param_groups: g['lr'] = g['base_lr'] * f
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); tot += loss.item(); done += 1
            if not math.isfinite(loss.item()): raise SystemExit('non-finite loss')
            if STOP_AFTER and done >= STOP_AFTER: print('TEST KILL', flush=True); os._exit(9)
            if (b + 1) % SAVE_EVERY == 0:
                save_point(ep, b + 1)
                print(f'save point: epoch {ep + 1} batch {b + 1}/{nb} loss {loss.item():.3f} {time.time() - t0:.0f}s', flush=True)
        acc, P, Y = evaluate(model, vl)
        hist.append(dict(epoch=ep + 1, loss=tot / nb, val_acc=acc, sec=time.time() - t0)); tot = 0.0; b0 = 0
        print(json.dumps(hist[-1]), 'peak GiB', round(torch.cuda.max_memory_allocated() / 2**30, 1), flush=True)
        if acc > best:
            best = acc
            atomic_save(dict(state=model.state_dict(), classes=tr.classes, size=SIZE, epoch=ep + 1), OUT / 'best.pt')
            per = {c: float((P.argmax(1)[Y == i] == i).float().mean()) for i, c in enumerate(tr.classes)}
            conf = np.zeros((len(tr.classes),) * 2, int)
            for i, j in zip(Y.tolist(), P.argmax(1).tolist()): conf[i, j] += 1
            atomic_text(json.dumps(dict(epoch=ep + 1, acc=acc, per_class=per, classes=tr.classes, confusion=conf.tolist()), indent=1), OUT / 'best_val.json')
        if ep + 1 == EPOCHS: atomic_save(dict(state=model.state_dict(), classes=tr.classes, size=SIZE, epoch=ep + 1), OUT / 'final.pt')
        save_point(ep + 1, 0)
        atomic_text(json.dumps(hist, indent=1), OUT / 'history.json')
    print('TRAINING_COMPLETE best val acc', best, flush=True)
