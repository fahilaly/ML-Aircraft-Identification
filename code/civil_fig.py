"""Civil aviation examples for the report: four civil test photographs through the dedicated civil pipeline."""
import sys, random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
sys.argv = ['x']
import mil_app
MODE = [m for m in mil_app.MODES if m.startswith('Civil')][0]
files = sorted(p for p in (mil_app.MIL / 'test_photos/civilian').glob('*.jpg') if p.name.startswith(('Boeing', 'Airbus')))
random.Random(4).shuffle(files); ok, bad = [], []
for f in files[:70]:
    true = f.name.split('__')[0].split('+'); img, found = mil_app.predict(f, MODE)
    pred = [x.split('. ')[1].split(' ')[0] for x in found]
    t = sorted(x.replace('Boeing', '').replace('Airbus', '') for x in true)
    if len(true) == 1 and len(pred) == 1 and img.width >= 700:
        (ok if pred[0] == t[0] else bad).append((f, img, t[0], pred[0]))
    if len(ok) >= 12 and len(bad) >= 2: break
print(len(ok), len(bad))
fams = []; pick = []
for x in ok:
    if x[2] not in fams + ['A380'] and len(pick) < 3: fams.append(x[2]); pick.append(x)
pick += bad[:1]; font = ImageFont.truetype('arial.ttf', 16); tiles = []
for f, img, t, p in pick:
    img.thumbnail((520, 360)); c = Image.new('RGB', (540, 410), 'white'); c.paste(img, ((540 - img.width) // 2, 40))
    ImageDraw.Draw(c).text((8, 8), f"{'Correct' if t == p else 'Wrong family'}. True: {t}. Predicted: {p}", fill=(0, 0, 0), font=font); tiles.append(c)
g = Image.new('RGB', (540 * 4, 410), 'white')
for i, c in enumerate(tiles): g.paste(c, (i * 540, 0))
g.save(mil_app.MIL / 'report_assets/qualitative_civil.jpg', quality=88); print([(t, p) for _, _, t, p in pick])
