"""Turning CNN outputs into honest percentages, and measuring them. Pure numpy."""
from __future__ import annotations
import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fake_pct(logit, threshold: float, temperature: float):
    """50% sits exactly on the decision line chosen on validation data."""
    return 100 * sigmoid((np.asarray(logit, float) - threshold) / temperature)


def auc(y, s) -> float:
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], np.sort(s[y == 0])
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    less = np.searchsorted(neg, pos, "left")
    equal = np.searchsorted(neg, pos, "right") - less
    return float((less + 0.5 * equal).sum() / (len(pos) * len(neg)))


def balanced_accuracy(y, pred) -> float:
    y, pred = np.asarray(y), np.asarray(pred)
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def fit_threshold_temperature(logits, y):
    """Threshold = best balanced accuracy on validation. Temperature = least log-loss around that threshold."""
    z, y = np.asarray(logits, float), np.asarray(y, int)
    u = np.unique(z)
    cands = np.concatenate([[u[0] - 1], (u[1:] + u[:-1]) / 2, [u[-1] + 1]])
    scores = np.array([balanced_accuracy(y, (z > t).astype(int)) for t in cands])
    best = cands[scores >= scores.max() - 1e-12]
    threshold = float(best[len(best) // 2])
    w = np.where(y == 1, 0.5 / max((y == 1).sum(), 1), 0.5 / max((y == 0).sum(), 1))
    # floor of 0.5 avoids fake "100.0%" certainty when the validation set is small and perfectly separated
    temps = np.exp(np.linspace(np.log(0.5), np.log(10), 60))

    def loss(T):
        p = np.clip(sigmoid((z - threshold) / T), 1e-7, 1 - 1e-7)
        return -(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum()

    return threshold, float(min(temps, key=loss))


def report(y, logits, threshold, sources=None) -> dict:
    """y: 1 = fake/forged. Per-source accuracy shows e.g. how often YOUR phone files are judged correctly."""
    y, z = np.asarray(y, int), np.asarray(logits, float)
    pred = (z > threshold).astype(int)
    out = {"n": int(len(y)), "accuracy_pct": round(100 * float((pred == y).mean()), 2),
           "balanced_accuracy_pct": round(100 * balanced_accuracy(y, pred), 2), "roc_auc": round(auc(y, z), 4),
           "real_called_fake_pct": round(100 * float(pred[y == 0].mean()), 2) if (y == 0).any() else None,
           "fake_called_real_pct": round(100 * float(1 - pred[y == 1].mean()), 2) if (y == 1).any() else None}
    if sources is not None:
        src = np.asarray(sources)
        out["per_source"] = {s: {"n": int((src == s).sum()), "correct_pct": round(100 * float((pred == y)[src == s].mean()), 2)}
                             for s in sorted(set(sources))}
    return out
