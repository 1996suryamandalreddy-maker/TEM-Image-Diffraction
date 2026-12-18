"""Evaluation statistics (V3): cluster bootstrap by independent parent specimen, paired comparisons, calibration.

Rows that share a parent structure (the same simulated specimen at other temperatures, camera lengths, doses or crops)
are not independent evidence; every interval here resamples GROUPS (parents) with replacement and keeps all rows of a
drawn group together. Reported with the number of groups and rows; with few groups the interval is itself uncertain.
"""
import numpy as np


def _groups(groups):
    g = np.asarray(groups)
    u, inv = np.unique(g, return_inverse=True)
    return u, inv


def cluster_ci(x, groups, n=2000, seed=0, stat=np.mean, level=0.95):
    x = np.asarray(x, float)
    u, inv = _groups(groups)
    idx = [np.nonzero(inv == i)[0] for i in range(len(u))]
    rng = np.random.default_rng(seed)
    b = []
    for _ in range(n):
        pick = rng.integers(0, len(u), len(u))
        b.append(stat(np.concatenate([x[idx[i]] for i in pick])))
    lo, hi = np.percentile(b, [50 * (1 - level), 100 - 50 * (1 - level)])
    return dict(mean=float(stat(x)), ci=(round(float(lo), 4), round(float(hi), 4)), n_rows=int(len(x)), n_groups=int(len(u)))


def paired_cluster(a, b, groups, n=2000, seed=0, level=0.95):
    """Mean of (b - a) on identical rows, cluster-bootstrap CI by group. Positive = b better (for scores)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = cluster_ci(b - a, groups, n, seed, level=level)
    d.update(mean_a=float(a.mean()), mean_b=float(b.mean()))
    return d


def brier(probs, truth_idx):
    """Multi-class Brier score: mean over rows of sum_k (p_k - 1[k = truth])^2."""
    P = np.asarray(probs, float)
    Y = np.zeros_like(P)
    Y[np.arange(len(P)), np.asarray(truth_idx)] = 1
    return float(((P - Y) ** 2).sum(1).mean())


def reliability(conf, correct, bins=(0.0, 0.34, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001)):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.any():
            out.append(dict(lo=lo, hi=min(hi, 1.0), n=int(m.sum()), mean_conf=round(float(conf[m].mean()), 4),
                            accuracy=round(float(correct[m].mean()), 4)))
    ece = sum(o["n"] * abs(o["mean_conf"] - o["accuracy"]) for o in out) / max(len(conf), 1)
    return out, float(ece)


def accuracy_vs_coverage(conf, correct, coverages=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    order = np.argsort(-conf)
    out = []
    for c in coverages:
        k = max(1, int(round(c * len(conf))))
        out.append(dict(coverage=c, n=k, accuracy=round(float(correct[order[:k]].mean()), 4),
                        min_conf=round(float(conf[order[k - 1]]), 4)))
    return out


def fit_temperature(logits, truth_idx, grid=np.exp(np.linspace(np.log(0.05), np.log(50), 200))):
    """Temperature T minimising the multi-class NLL of softmax(logits / T) (calibration split only)."""
    L = np.asarray(logits, float)
    y = np.asarray(truth_idx)
    best = None
    for T in grid:
        Z = L / T
        Z = Z - Z.max(1, keepdims=True)
        lp = Z - np.log(np.exp(Z).sum(1, keepdims=True))
        nll = float(-lp[np.arange(len(y)), y].mean())
        if best is None or nll < best[1]:
            best = (float(T), nll)
    return best
