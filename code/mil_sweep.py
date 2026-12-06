"""Sweep the cached two-stage predictions on validation: detector cutoff, margin set, namer cutoff.
Prints the best settings at several precision floors next to the single-stage YOLO11s baseline.
usage: mil_sweep.py <cache.pkl> [<cache2.pkl> ...]   (several caches = average their namer probabilities)"""
import sys, json, pickle, itertools, numpy as np
from pathlib import Path
from mil_common import MIL
from mil_score import score

caches = [pickle.loads(Path(p).read_bytes()) for p in sys.argv[1:]]
C = caches[0]; to_names = C['to_names']
for c in caches[1:]:
    assert [d['file'] for d in c['data']] == [d['file'] for d in C['data']] and c['finder'] == C['finder']


def build(margins):
    out = []
    for i, d in enumerate(C['data']):
        if not d['boxes']:
            out.append((d['truth'], [])); continue
        p = sum(c['data'][i]['probs'][m].astype(np.float32) for c in caches for m in margins) / (len(caches) * len(margins))
        j = p.argmax(1); preds = []
        for bx, s, jj, pp in zip(d['boxes'], d['det'], j, p):
            preds.append(dict(box=bx, family=int(to_names[jj]), det=float(s), cls=float(pp[jj]), score=float(s * pp[jj])))
        out.append((d['truth'], [q for q in preds if q['family'] >= 0]))
    return out


if __name__ == '__main__':
    rows = []
    for ms in ((.06,), (0, .06, .15), (0, .06), (.06, .15)):
        data = build(ms)
        for dmin, cmin in itertools.product((.05, .1, .15, .2, .25, .3, .4), (0, .2, .3, .4, .5, .6)):
            r = score(data, lambda p: p['det'] >= dmin and p['cls'] >= cmin)
            rows.append(dict(margins=ms, det=dmin, cls=cmin, **{k: r['military'][k] for k in ('correct', 'annotated', 'emitted', 'located', 'recall', 'precision')},
                             civilian=r['civilian']))
    base = json.loads((MIL / 'baseline_val.json').read_text())['sweep']
    report = {'caches': sys.argv[1:], 'best_at_precision': {}, 'baseline_best_at_precision': {}}
    for floor in (.5, .6, .7, .8):
        ok = [r for r in rows if r['precision'] >= floor]
        report['best_at_precision'][floor] = max(ok, key=lambda r: r['correct']) if ok else None
        bo = [dict(det=float(c), **v['military']) for c, v in base.items() if v['military']['precision'] >= floor]
        report['baseline_best_at_precision'][floor] = max(bo, key=lambda r: r['correct']) if bo else None
        b = report['baseline_best_at_precision'][floor]; t = report['best_at_precision'][floor]
        print(f'precision >= {floor}: two-stage', t and {k: t[k] for k in ('margins', 'det', 'cls', 'correct', 'recall', 'precision')},
              '| baseline', b and {k: b[k] for k in ('det', 'correct', 'recall', 'precision')})
    best = max(rows, key=lambda r: r['correct']); print('max recall', {k: best[k] for k in ('margins', 'det', 'cls', 'recall', 'precision')})
    report['rows'] = rows
    name = '+'.join(Path(p).stem for p in sys.argv[1:])
    (MIL / f'sweep_{name}.json').write_text(json.dumps(report, indent=1, default=str))
