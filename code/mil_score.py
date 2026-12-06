"""Scoring for military identification (same rule as civilian: correct type and IoU >= .5, one-to-one, highest score first).
Military score: truth = military boxes only; predictions = boxes given a military label. Civilian-labelled predictions are scored separately."""
import numpy as np
from mil_common import CIVIL, counts


def split_truth(truth, civil):
    return [t for t in truth if (t[0] in CIVIL) == civil]


def score(data, keep):
    """data: [(truth, preds)], preds: [{box, family, det, cls, score}]; keep(pred) -> bool. Returns dict for military and all."""
    out = {}
    for name, civil in (('military', False), ('civilian', True)):
        tot = np.zeros(3, int); loc = np.zeros(3, int)
        for truth, preds in data:
            t = split_truth(truth, civil)
            p = [q for q in preds if keep(q) and ((q['family'] in CIVIL) == civil)]
            tot += counts(t, p); loc += counts(t, p, label=False)
        a, n, e = map(int, tot)
        out[name] = dict(correct=a, annotated=n, emitted=e, located=int(loc[0]),
                         recall=round(a / max(1, n), 4), precision=round(a / max(1, e), 4))
    return out
