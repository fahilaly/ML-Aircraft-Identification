"""Error analysis of the frozen test predictions (reads results_test/test_predictions.pkl; no new test inference).
For each military aircraft at the main operating point: identified / found-but-wrong-type / missed.
Writes results_test/analysis/{errors.json, per_type.csv, confusion_test.png, learning_curves.png, size_recall.png}."""
import json, pickle, csv, collections, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from mil_common import MIL, NAMES, CIVIL, iou

DM, CM = .15, .2
OUT = MIL / 'results_test/analysis'; OUT.mkdir(parents=True, exist_ok=True)
P = pickle.loads((MIL / 'results_test/test_predictions.pkl').read_bytes())
flagged = set(json.loads((MIL / 'leak.json').read_text())['flagged_eval_images']['test'])


def match(truth, preds, label):
    """Same rule as common.counts; returns {truth index: pred} for matched truths."""
    used = {}
    for p in sorted(preds, key=lambda p: -p['score']):
        best, bj = .5, None
        for j, (fam, b) in enumerate(truth):
            if j in used or (label and fam != p['family']): continue
            v = iou(p['box'], b)
            if v >= best: best, bj = v, j
        if bj is not None: used[bj] = p
    return used


stat = collections.defaultdict(lambda: collections.Counter()); conf = collections.Counter(); sizes = []
fp_wrong = collections.Counter(); emitted = collections.Counter()
for (truth, preds), f in zip(P['data'], P['files']):
    t = [x for x in truth if x[0] not in CIVIL]
    p = [q for q in preds if q['det'] >= DM and q['cls'] >= CM and q['family'] not in CIVIL]
    for q in p: emitted[q['family']] += 1
    ok, loc = match(t, p, True), match(t, p, False)
    for j, (fam, b) in enumerate(t):
        area = (b[2] - b[0]) * (b[3] - b[1])
        if j in ok: s = 'identified'
        elif j in loc: s = 'wrong_type'; conf[(fam, loc[j]['family'])] += 1
        else: s = 'missed'
        stat[fam][s] += 1; sizes.append((area, s == 'identified'))
    for j, q in ok.items(): pass

rows = []
for i in sorted(stat, key=lambda i: NAMES[i]):
    c = stat[i]; n = sum(c.values()); tp = c['identified']
    rows.append(dict(type=NAMES[i], aircraft=n, identified=tp, wrong_type=c['wrong_type'], missed=c['missed'],
                     recall=round(tp / n, 3), precision=round(tp / emitted[i], 3) if emitted[i] else None))
with open(OUT / 'per_type.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
tot = collections.Counter(); [tot.update(c) for c in stat.values()]
worst = sorted([r for r in rows if r['aircraft'] >= 10], key=lambda r: r['recall'])[:12]
pairs = [dict(true=NAMES[a], predicted=NAMES[b], count=n) for (a, b), n in conf.most_common(20)]
area = np.array([a for a, _ in sizes]); hit = np.array([h for _, h in sizes])
qs = np.quantile(area, [0, .2, .4, .6, .8, 1]); bins = []
for lo, hi in zip(qs[:-1], qs[1:]):
    m = (area >= lo) & (area <= hi); bins.append(dict(px_area=f'{int(lo)}-{int(hi)}', aircraft=int(m.sum()), recall=round(float(hit[m].mean()), 3)))
json.dump(dict(point=dict(det=DM, cls=CM), totals=dict(tot), worst_types=worst, top_confusions=pairs, recall_by_size_quintile=bins),
          open(OUT / 'errors.json', 'w'), indent=1)

# figures
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot([b['px_area'].split('-')[1] for b in bins], [b['recall'] for b in bins], marker='o')
ax.set_xlabel('box area upper bound (pixels), by fifths of test aircraft'); ax.set_ylabel('identified'); ax.set_ylim(0, 1)
ax.set_title('Test recall by aircraft size'); fig.tight_layout(); fig.savefig(OUT / 'size_recall.png', dpi=150); plt.close(fig)

import csv as _c
fr = list(_c.DictReader(open(MIL / 'runs/find_s960/results.csv')))
fr = [{k.strip(): v for k, v in r.items()} for r in fr]
nh = json.loads((MIL / 'runs/namer_vitb336/history.json').read_text())
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
e = [int(r['epoch']) for r in fr]
ax[0].plot(e, [float(r['metrics/recall(B)']) for r in fr], label='box recall'); ax[0].plot(e, [float(r['metrics/mAP50-95(B)']) for r in fr], label='mAP50-95')
ax[0].plot(e, [float(r['metrics/precision(B)']) for r in fr], label='box precision')
ax[0].set_title('Finder (validation)'); ax[0].set_xlabel('epoch'); ax[0].legend()
a2 = ax[1].twinx()
ax[1].plot([h['epoch'] for h in nh], [h['val_acc'] for h in nh], 'C0-o', label='val accuracy'); ax[1].set_ylabel('validation accuracy')
a2.plot([h['epoch'] for h in nh], [h['loss'] for h in nh], 'C1--s', label='train loss'); a2.set_ylabel('training loss')
ax[1].set_title('Namer'); ax[1].set_xlabel('epoch'); fig.tight_layout(); fig.savefig(OUT / 'learning_curves.png', dpi=150); plt.close(fig)

idx = [i for i in sorted(stat, key=lambda i: NAMES[i])]
M = np.zeros((len(idx), len(idx)))
pos = {k: n for n, k in enumerate(idx)}
for i in idx: M[pos[i], pos[i]] = stat[i]['identified']
for (a, b), n in conf.items():
    if a in pos and b in pos: M[pos[a], pos[b]] += n
M = M / np.maximum(1, M.sum(1, keepdims=True))
fig, ax = plt.subplots(figsize=(16, 16)); ax.imshow(M, cmap='Blues', vmin=0, vmax=1)
ax.set_xticks(range(len(idx))); ax.set_yticks(range(len(idx)))
ax.set_xticklabels([NAMES[i] for i in idx], rotation=90, fontsize=6); ax.set_yticklabels([NAMES[i] for i in idx], fontsize=6)
ax.set_xlabel('predicted type (found aircraft only)'); ax.set_ylabel('true type'); ax.set_title('Test confusion, row-normalised')
fig.tight_layout(); fig.savefig(OUT / 'confusion_test.png', dpi=150); plt.close(fig)

print('totals', dict(tot))
print('worst types', [(r['type'], r['aircraft'], r['recall']) for r in worst])
print('top confusions', [(p['true'], p['predicted'], p['count']) for p in pairs[:12]])
print('size', bins)
