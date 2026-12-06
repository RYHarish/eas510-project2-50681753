"""Error analysis: which malware does each model miss at the 1%-FPR operating point?

"Missed" = malicious test sample scored at or below the threshold chosen on validation
rows for a 1% false-positive rate (the same operating point as recall@1.0%fpr).

Outputs (in the experiment's results folder):
    missed_by_month.csv          miss rate of malicious test samples per first-seen month
    missed_by_family.csv         (full data) miss rate per AVClass family, with how many
                                 samples of that family the model was trained on
    missed_seen_vs_unseen.csv    (full data) miss rate for families present / absent in the
                                 fit rows: does the time split fail on *new* families?
    missed_by_family.png         (full data) top families, best model, both splits
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TARGET_FPR = 0.01
TOP_FAMILIES = 15


def _missed_frame(ds, splits, results) -> pd.DataFrame:
    """One row per (split, model, malicious test sample)."""
    parts = []
    for (split, model), (score, thr) in results.items():
        fit, _val, te = splits[split]
        mal = ds.y[te] == 1
        idx = te[mal]
        parts.append(pd.DataFrame({
            "split": split, "model": model, "row": idx, "month": ds.month[idx],
            "family": ds.family[idx] if ds.family is not None else "",
            "missed": score[mal] <= thr[TARGET_FPR]}))
    return pd.concat(parts, ignore_index=True)


def run_error_analysis(ds, splits, results, best_model: str, out_dir) -> None:
    df = _missed_frame(ds, splits, results)
    by_month = (df.groupby(["split", "model", "month"])
                  .agg(n_malicious=("missed", "size"), missed=("missed", "sum")).reset_index())
    by_month["miss_rate"] = (by_month.missed / by_month.n_malicious).round(4)
    by_month.to_csv(out_dir / "missed_by_month.csv", index=False)

    if ds.family is None:
        print("[errors] no family labels (bundled sample): family analysis skipped")
        return

    df["family"] = df.family.replace("", "(no family label)")
    rows = []
    for split, (fit, _val, _te) in splits.items():
        fit_mal = ds.family[fit][ds.y[fit] == 1]
        seen = pd.Series(fit_mal).replace("", "(no family label)").value_counts()
        sub = df[df.split == split].copy()
        sub["n_fit_family"] = sub.family.map(seen).fillna(0).astype(int)
        sub["family_seen_in_fit"] = sub.n_fit_family > 0
        rows.append(sub)
    df = pd.concat(rows, ignore_index=True)

    fam = (df.groupby(["split", "model", "family"])
             .agg(n_malicious=("missed", "size"), missed=("missed", "sum"),
                  n_fit_family=("n_fit_family", "first")).reset_index())
    fam["miss_rate"] = (fam.missed / fam.n_malicious).round(4)
    fam.sort_values(["split", "model", "n_malicious"], ascending=[True, True, False]).to_csv(
        out_dir / "missed_by_family.csv", index=False)

    real = df[df.family != "(no family label)"]
    seen = (real.groupby(["split", "model", "family_seen_in_fit"])
                .agg(n_malicious=("missed", "size"), missed=("missed", "sum")).reset_index())
    seen["miss_rate"] = (seen.missed / seen.n_malicious).round(4)
    seen.to_csv(out_dir / "missed_seen_vs_unseen.csv", index=False)
    print("[errors] miss rate by whether the family appears in the fit rows:")
    print(seen.to_string(index=False))

    _plot_families(fam[fam.model == best_model], best_model, out_dir)


def _plot_families(fam: pd.DataFrame, model: str, out_dir) -> None:
    time = fam[fam.split == "time"].nlargest(TOP_FAMILIES, "n_malicious")
    order = time.family.tolist()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    y = np.arange(len(order))
    for k, (split, off) in enumerate([("random", -0.2), ("time", 0.2)]):
        s = fam[fam.split == split].set_index("family").reindex(order)
        ax.barh(y + off, s.miss_rate.fillna(0), height=0.4, label=f"{split} split")
    labels = [f"{f} (test n={n}, fit n={m})" for f, n, m in
              zip(order, time.n_malicious, time.n_fit_family)]
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("share of malicious test samples missed at 1% FPR (lower is better)")
    ax.set_title(f"Missed malware by AVClass family: {model}\n"
                 f"(15 largest families in the Jul-Dec test months; fit n = time-split training count)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "missed_by_family.png", dpi=130)
    plt.close(fig)
