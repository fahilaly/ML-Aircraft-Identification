"""Single-class 'aircraft' YOLO dataset for the finder: all 114 classes merged.
Images are hard links to the clean copy (no extra disk); labels rewritten with class 0. Train/val only."""
import os
from pathlib import Path
from mil_common import MIL, split, label_path

OUT = MIL / 'find'

if __name__ == '__main__':
    for s in ('train', 'val'):
        (OUT / 'images' / s).mkdir(parents=True, exist_ok=True); (OUT / 'labels' / s).mkdir(parents=True, exist_ok=True)
        n = boxes = 0
        for img in split(s):
            dst = OUT / 'images' / s / img.name
            if not dst.exists():
                os.link(img, dst)
            lp = label_path(img)
            lines = []
            if lp.exists():
                for line in lp.read_text().split('\n'):
                    v = line.split()
                    if len(v) == 5:
                        lines.append('0 ' + ' '.join(v[1:]))
            (OUT / 'labels' / s / (img.stem + '.txt')).write_text('\n'.join(lines))
            n += 1; boxes += len(lines)
        print(s, 'images', n, 'boxes', boxes, flush=True)
    (OUT / 'data.yaml').write_text(f'path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: aircraft\n')
