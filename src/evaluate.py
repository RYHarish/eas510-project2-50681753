"""Metrics: ROC-AUC, precision/recall/F1, confusion matrix, recall at fixed FPR.

Recall at a fixed false-positive rate is measured with a threshold chosen on the
validation rows (`threshold_at_fpr`) and then applied unchanged to the test rows.
`roc_recall@...` is the optimistic value read off the test ROC curve itself (the
threshold is effectively picked on test); it is kept only for comparison.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)

import config


def threshold_at_fpr(y_val, score_val, target_fpr):
    """Score threshold whose validation FPR is <= target. Samples with score > threshold
    are flagged malicious. Ties at the threshold are not flagged, so coarse scores (e.g.
    a decision tree's leaf probabilities) can give a threshold that flags very little."""
    neg = np.sort(np.asarray(score_val)[np.asarray(y_val) == 0])
    k = int(np.floor(target_fpr * len(neg)))   # false positives allowed on validation
    return float(neg[len(neg) - 1 - k])


def roc_recall_at_fpr(y, score, target_fpr):
    """Highest TPR achievable while keeping FPR <= target, read off the ROC curve of the
    same data (optimistic: the threshold is chosen on the rows being scored)."""
    fpr, tpr, _ = roc_curve(y, score)
    ok = fpr <= target_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def metrics(y, score, pred, thresholds: dict) -> dict:
    """`score` ranks samples (ROC-AUC, recall@FPR); `pred` is the model's default 0/1 decision;
    `thresholds` maps each FPR target to the threshold chosen on validation."""
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {"n": len(y), "roc_auc": roc_auc_score(y, score),
           "precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred, zero_division=0),
           "f1": f1_score(y, pred, zero_division=0),
           "fpr": fp / max(fp + tn, 1), "tn": tn, "fp": fp, "fn": fn, "tp": tp}
    pos, neg = score[y == 1], score[y == 0]
    for t in config.FPR_TARGETS:
        out[f"recall@{t:.1%}fpr"] = float((pos > thresholds[t]).mean()) if len(pos) else 0.0
        # FPR the validation threshold actually produces on these rows (drift moves it)
        out[f"test_fpr@{t:.1%}fpr"] = float((neg > thresholds[t]).mean()) if len(neg) else 0.0
        out[f"roc_recall@{t:.1%}fpr"] = roc_recall_at_fpr(y, score, t)
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v)) for k, v in out.items()}


def per_month(y, score, pred, month, thresholds: dict) -> pd.DataFrame:
    rows = []
    for m in np.unique(month):
        k = month == m
        if len(np.unique(y[k])) < 2:
            continue
        rows.append({"month": m, **metrics(y[k], score[k], pred[k], thresholds)})
    return pd.DataFrame(rows)
