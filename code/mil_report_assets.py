"""Tables and figures for the report. Reads saved predictions only (no new test inference).
Writes report_assets/{metrics.json, *.png}."""
import json, pickle, sys, csv, collections, random, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont
from mil_common import MIL, NAMES, CIVIL, iou, split, load
from mil_score import score

OUT = MIL / 'report_assets'; OUT.mkdir(exist_ok=True)
R = {}
IOUS = np.arange(.5, .96, .05)


def ap_table(data, mil_only=True):
    """COCO-style AP per class (101-point), from [(truth, preds)] with preds scored by 'score'. Returns mAP50, mAP50-95."""
    classes = sorted({t[0] for truth, _ in data for t in truth if not (mil_only and t[0] in CIVIL)})
    aps = np.zeros((len(classes), len(IOUS)))
    for ci, c in enumerate(classes):
        recs = []; npos = 0
        for k, (truth, preds) in enumerate(data):
            g = [b for f, b in truth if f == c]; npos += len(g)
            p = sorted([q for q in preds if q['family'] == c], key=lambda q: -q['score'])
            if not p: continue
            M = np.array([[iou(q['box'], b) for b in g] for q in p]) if g else np.zeros((len(p), 0))
            for ti, thr in enumerate(IOUS):
                used = set()
                for pi, q in enumerate(p):
                    best, bj = thr, None
                    for j in range(len(g)):
                        if j not in used and M[pi, j] >= best: best, bj = M[pi, j], j
                    if bj is not None: used.add(bj)
                    recs.append((ti, q['score'], bj is not None))
        for ti in range(len(IOUS)):
            r = sorted([(s, tp) for t, s, tp in recs if t == ti], key=lambda x: -x[0])
            if not r or not npos: continue
            tp = np.cumsum([x[1] for x in r]); fp = np.cumsum([not x[1] for x in r])
            rec = tp / npos; prec = tp / (tp + fp)
            for i in range(len(prec) - 2, -1, -1): prec[i] = max(prec[i], prec[i + 1])
            aps[ci, ti] = np.mean([prec[np.searchsorted(rec, x, side='left')] if x <= rec[-1] else 0 for x in np.linspace(0, 1, 101)])
    return dict(classes=len(classes), mAP50=round(float(aps[:, 0].mean()), 4), mAP50_95=round(float(aps.mean()), 4))


# ---------- test metrics ----------
T = pickle.loads((MIL / 'results_test/test_predictions.pkl').read_bytes())
B = pickle.loads((MIL / 'cache/baseline_test.pkl').read_bytes())
res = json.loads((MIL / 'results_test/test_results.json').read_text())
R['test'] = dict(two_stage=res['two_stage'], baseline=res['baseline'], n_images=res['n_images'],
                 two_stage_map=ap_table(T['data']), baseline_map=ap_table(B))
print('test mAP', R['test']['two_stage_map'], R['test']['baseline_map'], flush=True)

# ---------- validation ablations ----------
sys.argv = ['x', str(MIL / 'cache/two_stage_val.pkl')]
import mil_sweep as S
val = {}
for name, ms, dm, cm in (('one crop margin (6%)', (.06,), .15, .2), ('three crop margins (0, 6%, 15%)', (0, .06, .15), .15, .2),
                         ('three margins, no namer cutoff', (0, .06, .15), .15, 0), ('three margins, det .40', (0, .06, .15), .40, .2)):
    val[name] = score(S.build(ms), lambda p: p['det'] >= dm and p['cls'] >= cm)['military']
bv = json.loads((MIL / 'baseline_val.json').read_text())['sweep']
R['val'] = dict(two_stage=val, baseline={c: v['military'] for c, v in bv.items()})
BV = pickle.loads((MIL / 'cache/baseline_val.pkl').read_bytes())
R['val']['two_stage_map'] = ap_table(S.build((0, .06, .15))); R['val']['baseline_map'] = ap_table(BV)
print('val mAP', R['val']['two_stage_map'], R['val']['baseline_map'], flush=True)
R['namer_history'] = json.loads((MIL / 'runs/namer_vitb336/history.json').read_text())
fr = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(MIL / 'runs/find_s960/results.csv'))]
R['finder_history'] = [{k: float(v) for k, v in r.items()} for r in fr]
R['leak'] = {k: v for k, v in json.loads((MIL / 'leak.json').read_text()).items() if not k.startswith('flagged')}
R['leak']['flagged_train_images'] = len(json.loads((MIL / 'leak.json').read_text())['flagged_train_images'])
R['errors'] = json.loads((MIL / 'results_test/analysis/errors.json').read_text())

# precision-recall operating curves on validation
fig, ax = plt.subplots(figsize=(6, 4.2)); data = S.build((0, .06, .15)); pts = []
for dm in (.03, .05, .1, .15, .2, .3, .4, .5, .6, .7, .8):
    for cm in (0, .2, .4, .6, .8):
        r = score(data, lambda p: p['det'] >= dm and p['cls'] >= cm)['military']; pts.append((r['recall'], r['precision']))
pts.sort(); front = [p for i, p in enumerate(pts) if all(q[1] <= p[1] for q in pts[i + 1:])]
ax.plot([p[0] for p in front], [p[1] for p in front], 'C0-o', ms=3, label='Two-stage (finder + namer)')
bp = [(score(BV, lambda p, c=c: p['det'] >= c)['military']) for c in (.01, .05, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8)]
ax.plot([r['recall'] for r in bp], [r['precision'] for r in bp], 'C3-s', ms=3, label='Baseline YOLO11s (single stage)')
ax.set_xlabel('recall (aircraft identified)'); ax.set_ylabel('precision'); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend(loc='lower left')
ax.set_title('Validation: precision vs recall'); fig.tight_layout(); fig.savefig(OUT / 'pr_curve.png', dpi=170); plt.close(fig)

# ---------- learning curves (train and validation) ----------
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8)); e = [r['epoch'] for r in R['finder_history']]
ax[0].plot(e, [r['train/box_loss'] for r in R['finder_history']], 'C1-o', ms=3, label='train box loss')
ax[0].plot(e, [r['val/box_loss'] for r in R['finder_history']], 'C0-s', ms=3, label='validation box loss')
ax[0].set_title('Finder: loss'); ax[0].set_xlabel('epoch'); ax[0].legend()
ax[1].plot(e, [r['metrics/recall(B)'] for r in R['finder_history']], label='val box recall')
ax[1].plot(e, [r['metrics/precision(B)'] for r in R['finder_history']], label='val box precision')
ax[1].plot(e, [r['metrics/mAP50-95(B)'] for r in R['finder_history']], label='val mAP50-95')
ax[1].set_title('Finder: validation metrics'); ax[1].set_xlabel('epoch'); ax[1].legend()
h = R['namer_history']; a2 = ax[2].twinx()
l1, = ax[2].plot([x['epoch'] for x in h], [x['val_acc'] for x in h], 'C0-o', ms=3); l2, = a2.plot([x['epoch'] for x in h], [x['loss'] for x in h], 'C1--s', ms=3)
ax[2].set_ylabel('validation accuracy'); a2.set_ylabel('training loss'); ax[2].set_xlabel('epoch'); ax[2].set_title('Namer')
ax[2].legend([l1, l2], ['validation accuracy', 'training loss'], loc='center right')
fig.tight_layout(); fig.savefig(OUT / 'learning_curves.png', dpi=170); plt.close(fig)

# ---------- class balance ----------
cnt = {d.name: sum(1 for _ in d.iterdir()) for d in (MIL / 'namer/train').iterdir() if d.is_dir()}
R['class_counts_train'] = cnt; items = sorted(cnt.items(), key=lambda x: -x[1])
fig, ax = plt.subplots(figsize=(13, 3.6))
ax.bar(range(len(items)), [v for _, v in items], color=['C3' if k.startswith(('Boeing', 'Airbus')) else 'C0' for k, _ in items])
ax.set_xticks(range(len(items))); ax.set_xticklabels([k for k, _ in items], rotation=90, fontsize=5.5)
ax.set_ylabel('training aircraft (boxes)'); ax.set_title('Class balance in training: 103 military types (blue) and 11 civilian families (red)')
ax.set_xlim(-1, len(items)); fig.tight_layout(); fig.savefig(OUT / 'class_balance.png', dpi=170); plt.close(fig)
v = np.array(sorted(cnt.values())); R['class_balance'] = dict(min=int(v[0]), median=int(np.median(v)), max=int(v[-1]), ratio=round(float(v[-1] / v[0]), 1))

# ---------- box size distribution ----------
areas = []
for img in split('val')[::4]:
    try:
        rgb, truth = load(img)
        areas += [((b[2] - b[0]) * (b[3] - b[1])) ** .5 for _, b in truth]
    except Exception: pass
R['box_side_px_val_sample'] = dict(n=len(areas), **{f'q{int(q*100)}': int(np.quantile(areas, q)) for q in (.1, .25, .5, .75, .9)})

# ---------- per-type recall figure (test) ----------
rows = list(csv.DictReader(open(MIL / 'results_test/analysis/per_type.csv')))
rows = sorted([r for r in rows if int(r['aircraft']) >= 10], key=lambda r: float(r['recall']))
fig, ax = plt.subplots(figsize=(13, 3.6))
ax.bar(range(len(rows)), [float(r['recall']) for r in rows], color='C0'); ax.axhline(.9007, color='k', ls='--', lw=.8)
ax.set_xticks(range(len(rows))); ax.set_xticklabels([f"{r['type']} ({r['aircraft']})" for r in rows], rotation=90, fontsize=5.5)
ax.set_ylabel('identified (recall)'); ax.set_title('Test recall per type (types with at least 10 test aircraft; count in brackets; dashed = overall)')
ax.set_xlim(-1, len(rows)); fig.tight_layout(); fig.savefig(OUT / 'per_type_recall.png', dpi=170); plt.close(fig)

# ---------- architecture diagram ----------
fig, ax = plt.subplots(figsize=(13, 4.2)); ax.axis('off'); ax.set_xlim(0, 13); ax.set_ylim(0, 4.2)
def box(x, y, w, h, text, c): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04', fc=c, ec='#173a5e', lw=1.2)); ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=8.5)
def arrow(x1, y1, x2, y2): ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='->', lw=1.4, color='#173a5e'))
box(.1, 1.5, 1.5, 1.2, 'Photo\n(any size)\nletterboxed\nto 960 px', '#eef3f8')
box(2.1, 1.2, 2.5, 1.8, 'STAGE 1: FINDER\nYOLO11s CNN, 1 class\nbackbone (C3k2, SPPF, C2PSA)\n+ PAN neck + 3 detect heads\n(strides 8/16/32)\nSiLU, 9.4 M parameters', '#d6e6f5')
box(5.1, 1.5, 1.7, 1.2, 'Aircraft boxes\nNMS IoU .6\nkeep score\n>= .15', '#eef3f8')
box(7.3, 1.5, 1.7, 1.2, 'Crop each box\n3 margins x flip\npad to square\n336 x 336', '#eef3f8')
box(9.5, 1.2, 2.2, 1.8, 'STAGE 2: NAMER\nDINOv2 ViT-B/14\n12 transformer blocks\n[CLS] + mean patch\n-> linear 1536->114\n86.7 M parameters', '#d6e6f5')
box(12.0, 1.5, .95, 1.2, 'softmax\naverage\nof 6 views\nkeep >= .2', '#eef3f8')
for a, b in ((1.6, 2.1), (4.6, 5.1), (6.8, 7.3), (9.0, 9.5), (11.7, 12.0)): arrow(a, 2.1, b, 2.1)
ax.text(6.5, .55, 'Output per aircraft: box (x1, y1, x2, y2), type (1 of 114), score = finder confidence x namer probability', ha='center', fontsize=9.5, style='italic')
ax.text(3.35, 3.35, 'loss: CIoU + DFL (box) + BCE (objectness/class)', ha='center', fontsize=8); ax.text(10.6, 3.35, 'loss: cross-entropy, label smoothing 0.1', ha='center', fontsize=8)
ax.set_title('Two-stage architecture: find, then name', fontsize=12); fig.tight_layout(); fig.savefig(OUT / 'architecture.png', dpi=170); plt.close(fig)

# ---------- qualitative test examples ----------
imgs = {p.name: p for p in split('test')}; random.seed(3); cand = collections.defaultdict(list)
for (truth, preds), f in zip(T['data'], T['files']):
    t = [x for x in truth if x[0] not in CIVIL]
    p = [q for q in preds if q['det'] >= .15 and q['cls'] >= .2]
    if not t or len(t) != len(truth): continue
    ok = [any(q['family'] == fam and iou(q['box'], b) >= .5 for q in p) for fam, b in t]
    loc = [any(iou(q['box'], b) >= .5 for q in p) for fam, b in t]
    big = min((b[2] - b[0]) * (b[3] - b[1]) for _, b in t)
    if all(ok) and len(p) == len(t): cand['ok_multi' if len(t) >= 3 else 'ok_single'].append(f)
    elif not all(loc) and big < 12000: cand['miss_small'].append(f)
    elif not all(loc): cand['miss_other'].append(f)
    elif not all(ok): cand['wrong_type'].append(f)
pick = [('Correct', random.sample(cand['ok_single'], 2)), ('Correct, several aircraft', random.sample(cand['ok_multi'], 2)),
        ('Missed: small aircraft', random.sample(cand['miss_small'], 2)), ('Wrong type', random.sample(cand['wrong_type'], 1)), ('Missed', random.sample(cand['miss_other'], 1))]
tiles = []; R['qualitative'] = []
for title, fs in pick:
    for f in fs:
        k = T['files'].index(f); truth, preds = T['data'][k]; rgb, _ = load(imgs[f]); dr = ImageDraw.Draw(rgb); w = max(3, rgb.width // 250)
        font = ImageFont.truetype('arial.ttf', max(14, rgb.width // 38))
        for fam, b in truth: dr.rectangle(b, outline=(255, 40, 40), width=w)
        keep = [q for q in preds if q['det'] >= .15 and q['cls'] >= .2]
        for q in keep:
            dr.rectangle([q['box'][0] + w, q['box'][1] + w, q['box'][2] - w, q['box'][3] - w], outline=(0, 220, 0), width=w)
            lab = f"{NAMES[q['family']]} {q['cls']:.0%}"; tb = dr.textbbox((q['box'][0], max(0, q['box'][1] - font.size - 4)), lab, font=font)
            dr.rectangle(tb, fill=(0, 220, 0)); dr.text(tb[:2], lab, fill=(0, 0, 0), font=font)
        rgb.thumbnail((520, 360)); t = Image.new('RGB', (540, 410), 'white'); t.paste(rgb, ((540 - rgb.width) // 2, 40))
        cap = f"{title}. True: {', '.join(sorted({NAMES[x[0]] for x in truth}))}"
        ImageDraw.Draw(t).text((8, 8), cap[:70], fill=(0, 0, 0), font=ImageFont.truetype('arial.ttf', 15)); tiles.append(t)
        R['qualitative'].append(dict(file=f, case=title, true=[NAMES[x[0]] for x in truth], predicted=[NAMES[q['family']] for q in keep]))
g = Image.new('RGB', (540 * 4, 410 * 2), 'white')
for i, t in enumerate(tiles): g.paste(t, ((i % 4) * 540, (i // 4) * 410))
g.save(OUT / 'qualitative.jpg', quality=88)
R['qualitative_pool'] = {k: len(v) for k, v in cand.items()}
(OUT / 'metrics.json').write_text(json.dumps(R, indent=1, default=str))
print('done', R['qualitative_pool'], R['class_balance'], R['box_side_px_val_sample'])
print(json.dumps(val, indent=0))
