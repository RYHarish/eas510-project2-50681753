"""Feature-group importance: which parts of the EMBER vector drive each model's decisions.

impurity_by_group   tree models: share of impurity-based importance per feature group
                    (summed over the group's columns; normalized to 1 per model)
group_permutation   any model: drop in validation ROC-AUC when all columns of one group
                    are shuffled together (rows permuted jointly, so within-group structure
                    is kept and only the link to the label is broken). Works the same for
                    every model, including gradient boosting, which has no built-in score.
"""
from __future__ import annotations

import numpy as np

from sklearn.metrics import roc_auc_score

import config
from src.features import GROUPS, feature_groups


def impurity_by_group(model) -> dict | None:
    """Share of the tree/forest's impurity importance that falls in each feature group."""
    imp = getattr(model, "feature_importances_", None)
    if imp is None:
        return None
    groups = feature_groups()
    total = imp.sum() or 1.0
    return {g: round(float(imp[groups == g].sum() / total), 4) for g, _ in GROUPS}


def group_permutation(model, X, y, score_fn, repeats: int = config.PERM_REPEATS,
                      seed: int = config.SEED) -> dict:
    """Mean drop in ROC-AUC on (X, y) when each feature group is permuted as a block."""
    rng = np.random.default_rng(seed)
    groups = feature_groups()
    base = roc_auc_score(y, score_fn(model, X))
    out = {}
    for g, _ in GROUPS:
        cols = np.flatnonzero(groups == g)
        drops = []
        for _ in range(repeats):
            Xp = np.array(X, copy=True)
            Xp[:, cols] = Xp[rng.permutation(len(Xp))][:, cols]
            drops.append(base - roc_auc_score(y, score_fn(model, Xp)))
        out[g] = round(float(np.mean(drops)), 4)
    return out
