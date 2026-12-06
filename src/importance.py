"""Feature-group importance: which parts of the EMBER vector drive each model's decisions.

impurity_by_group   tree models: share of impurity-based importance per feature group
                    (summed over the group's columns; normalized to 1 per model)
"""
from __future__ import annotations

import numpy as np

from src.features import GROUPS, feature_groups


def impurity_by_group(model) -> dict | None:
    """Share of the tree/forest's impurity importance that falls in each feature group."""
    imp = getattr(model, "feature_importances_", None)
    if imp is None:
        return None
    groups = feature_groups()
    total = imp.sum() or 1.0
    return {g: round(float(imp[groups == g].sum() / total), 4) for g, _ in GROUPS}
