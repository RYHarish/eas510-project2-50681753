"""Models.

Baselines (week 2): L1/L2 logistic regression via SGD and a decision tree.
Comparison models (week 3): random forest and histogram gradient boosting.

Logistic regression is fit with stochastic gradient descent on scaled features.
Scaling = signed log1p (tames heavy-tailed sizes/counts) then standardization.
Trees use raw features (they are invariant to monotone scaling).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

import config


def signed_log1p(X):
    return np.sign(X) * np.log1p(np.abs(X))


def linear_preprocessor():
    return [("log", FunctionTransformer(signed_log1p)), ("scale", StandardScaler())]


def baseline_models() -> dict[str, tuple[object, dict]]:
    """name -> (estimator, CV param grid)."""
    def logreg(penalty):
        # Averaged SGD (average=True) returns the mean of all iterates, which is almost never
        # exactly zero, so it erases L1 sparsity (about 2,170 of 2,381 weights on the sample stayed nonzero at
        # every alpha). L1 therefore uses the last iterate; L2 keeps averaging for stability.
        return Pipeline(linear_preprocessor() + [(
            "clf", SGDClassifier(loss="log_loss", penalty=penalty, max_iter=config.LOGREG_MAX_ITER,
                                 tol=1e-4, average=(penalty != "l1"),
                                 random_state=config.SEED))])
    return {
        "logreg_l1": (logreg("l1"), {"clf__alpha": config.LOGREG_L1_ALPHAS}),
        "logreg_l2": (logreg("l2"), {"clf__alpha": config.LOGREG_ALPHAS}),
        "decision_tree": (DecisionTreeClassifier(random_state=config.SEED), config.TREE_GRID),
    }


def comparison_models(sample: bool = False) -> dict[str, tuple[object, dict]]:
    """Tree ensembles compared against the baselines under the same splits and CV.
    sample=True uses the smaller SAMPLE_* settings so the bundled-sample run stays fast."""
    rf = RandomForestClassifier(n_estimators=config.RF_N_ESTIMATORS, n_jobs=1,
                                random_state=config.SEED)
    # early_stopping=False: every grid point trains the full HGB_MAX_ITER rounds, so CV
    # compares the grid fairly and no extra internal split of the fit rows is taken
    hgb = HistGradientBoostingClassifier(
        max_iter=config.SAMPLE_HGB_MAX_ITER if sample else config.HGB_MAX_ITER,
        early_stopping=False, random_state=config.SEED)
    return {"random_forest": (rf, config.SAMPLE_RF_GRID if sample else config.RF_GRID),
            "hist_gradient_boosting": (hgb, config.SAMPLE_HGB_GRID if sample else config.HGB_GRID)}


def all_models(sample: bool = False) -> dict[str, tuple[object, dict]]:
    return {**baseline_models(), **comparison_models(sample)}
