"""Random vs. time-based train/test splits over the same pool of samples."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

import config


def time_split(month: np.ndarray, train_end: str = config.TIME_TRAIN_END):
    """Train = first seen <= train_end; test = every later month."""
    train = np.flatnonzero(month <= train_end)
    test = np.flatnonzero(month > train_end)
    return train, test


def random_split(y: np.ndarray, n_train: int, seed: int = config.SEED):
    """Stratified random split with exactly n_train training rows."""
    idx = np.arange(len(y))
    train, test = train_test_split(idx, train_size=n_train, stratify=y, random_state=seed)
    return np.sort(train), np.sort(test)


def time_cv_folds(month: np.ndarray, n_folds: int = config.TIME_CV_FOLDS):
    """Expanding-window CV over months, for use as GridSearchCV's `cv`.

    `month` holds the first-seen month of each *training* row. With training months
    m1 < ... < mK, fold i validates on m(K-n_folds+i) and trains on every earlier month.
    Returns a list of (train_positions, val_positions) into the training rows.
    """
    months = np.unique(month)
    if len(months) <= n_folds:
        raise ValueError(f"need more than {n_folds} training months, got {len(months)}")
    folds = []
    for val_month in months[-n_folds:]:
        folds.append((np.flatnonzero(month < val_month), np.flatnonzero(month == val_month)))
    return folds


def make_splits(y: np.ndarray, month: np.ndarray, seed: int = config.SEED
                ) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """name -> (fit, val, test) row indices.

    fit:  rows the models are tuned (by CV) and fit on
    val:  held-out training-period rows, used only to choose decision thresholds
    test: rows used only for the final evaluation
    Both splits use the same number of fit, val and test rows.
    """
    t_train, t_test = time_split(month)
    val_months = np.unique(month[t_train])[-config.VAL_MONTHS:]
    t_val = t_train[np.isin(month[t_train], val_months)]
    t_fit = np.setdiff1d(t_train, t_val)

    r_train, r_test = random_split(y, n_train=len(t_train), seed=seed)
    r_fit, r_val = train_test_split(r_train, test_size=len(t_val), stratify=y[r_train],
                                    random_state=seed)
    return {"random": (np.sort(r_fit), np.sort(r_val), r_test),
            "time": (t_fit, t_val, t_test)}


def describe_splits(splits, y, month):
    import pandas as pd
    rows = []
    for name, (fit, val, te) in splits.items():
        for part, idx in [("fit", fit), ("val", val), ("test", te)]:
            rows.append({"split": name, "part": part, "n": len(idx),
                         "malicious_frac": round(float(y[idx].mean()), 4),
                         "first_month": min(month[idx]), "last_month": max(month[idx])})
    return pd.DataFrame(rows)
