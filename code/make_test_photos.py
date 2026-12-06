"""Fill test_photos/military and test_photos/civilian with held-out photos, named by their true type (hardlinks, no extra disk)."""
import os, json, shutil
from pathlib import Path
from mil_common import MIL, NAMES, CIVIL, split, label_path
H = Path('D:/ML-UQU/backups/civilian_final_20261204/holdout2026')
out = MIL / 'test_photos'
for s in ('military', 'civilian'): (out / s).mkdir(parents=True, exist_ok=True)
def link(src, dst):
    if dst.exists(): return
    try: os.link(src, dst)
    except OSError: shutil.copy2(src, dst)
n = {'military': 0, 'civilian': 0}
for img in split('test'):
    lp = label_path(img)
    ids = sorted({int(l.split()[0]) for l in lp.read_text().split('\n') if l.strip()}) if lp.exists() else []
    if not ids: continue
    civ = [i in CIVIL for i in ids]
    kind = 'civilian' if all(civ) else 'military' if not any(civ) else None
    if not kind: continue
    link(img, out / kind / ('+'.join(NAMES[i] for i in ids[:3]) + '__' + img.stem[:8] + '.jpg')); n[kind] += 1
for f, v in json.loads((H / 'labels.json').read_text()).items():
    fam = sorted({b['family'] for b in v.get('boxes', [])}); src = H / 'photos' / f
    if fam and src.exists(): link(src, out / 'civilian' / ('+'.join(fam[:3]) + '__new2026_' + Path(f).stem[-6:] + '.jpg')); n['civilian'] += 1
print(n)
