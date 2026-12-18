"""Small summariser for diffraction bench results: accuracy, score, confusion (used by the V3 scripts)."""
import collections
import numpy as np


def summ(R, by=None):
    def one(S):
        ok = np.array([r["pred_specimen"] == r["specimen"] for r in S]); sc = np.array([float(r["score"]) for r in S])
        conf = collections.defaultdict(collections.Counter)
        for r in S: conf[r["specimen"]][r["pred_specimen"]] += 1
        return dict(n=len(S), groups=len({r["group"] for r in S}), acc=round(float(ok.mean()), 4), score=round(float(sc.mean()), 3),
                    confusion={k: dict(v) for k, v in sorted(conf.items())})
    if not by:
        return one(R)
    return {k: one([r for r in R if r[by] == k]) for k in sorted({r[by] for r in R})}
