"""Move leak-flagged training photos out of the finder dataset (namer training skips them via leak.json)."""
import json, shutil
from mil_common import MIL

if __name__ == '__main__':
    flagged = json.loads((MIL / 'leak.json').read_text())['flagged_train_images']
    dst = MIL / 'find/excluded'; dst.mkdir(exist_ok=True); n = 0
    for stem in flagged:
        for sub, ext in (('images', '.jpg'), ('labels', '.txt')):
            p = MIL / 'find' / sub / 'train' / (stem + ext)
            if p.exists():
                shutil.move(p, dst / p.name); n += sub == 'images'
    for c in (MIL / 'find/labels').glob('*.cache'): c.unlink()
    print('flagged', len(flagged), 'moved images', n)
