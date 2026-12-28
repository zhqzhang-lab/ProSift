"""Target-level virtual screening metrics and macro averages."""

import numpy as np
import pandas as pd
from rdkit.ML.Scoring.Scoring import CalcBEDROC
from sklearn.metrics import roc_auc_score


def binary_activity(values):
    """Normalize boolean and 0/1 activity labels."""
    normalized = values.astype(str).str.strip().str.lower()
    labels = normalized.map({"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    if labels.isna().any():
        raise ValueError("Is_Active must contain boolean or numeric 0/1 labels")
    return labels.astype(int)


def compute_bedroc(y_true, y_scores, alpha=80.5):
    labels, scores = np.asarray(y_true), np.asarray(y_scores, dtype=float)
    mask = np.isfinite(labels) & np.isfinite(scores)
    labels, scores = labels[mask], scores[mask]
    if np.unique(labels).size < 2:
        return np.nan
    order = np.argsort(-scores, kind="stable")
    return float(CalcBEDROC(list(zip(scores[order], labels[order])), 1, alpha))


def compute_enrichment_factor(y_true, k_percent):
    """Evaluate enrichment in an already ranked list (highest score first)."""
    if not 0 < k_percent <= 100:
        raise ValueError("Enrichment cutoffs must lie in (0, 100]")
    labels = np.asarray(y_true, dtype=float)
    labels = labels[np.isfinite(labels)]
    active_count = labels.sum()
    if not active_count:
        return np.nan
    top_n = max(1, int(len(labels) * k_percent / 100))
    return float((labels[:top_n].sum() / top_n) / (active_count / len(labels)))


def evaluate_screening_dataframe(df, top_k_percents=(0.5, 1.0, 5.0)):
    """Print macro mean and median, returning them alongside target-level rows."""
    cutoffs = tuple(top_k_percents)
    if any(not 0 < cutoff <= 100 for cutoff in cutoffs):
        raise ValueError("Enrichment cutoffs must lie in (0, 100]")
    columns = ["AUROC", "BEDROC", *(f"EF_{k:g}%" for k in cutoffs)]
    data = df[["Target_ID", "Score", "Is_Active"]].dropna().copy()
    data["Score"] = pd.to_numeric(data["Score"], errors="raise")
    data = data.loc[np.isfinite(data["Score"])]
    data["Is_Active"] = binary_activity(data["Is_Active"])

    per_target = {}
    for target, group in data.groupby("Target_ID", sort=False):
        ordered = group.sort_values("Score", ascending=False, kind="stable")
        labels, scores = ordered["Is_Active"].to_numpy(), ordered["Score"].to_numpy()
        if np.unique(labels).size < 2:
            continue
        metrics = [float(roc_auc_score(labels, scores)), compute_bedroc(labels, scores)]
        metrics.extend(compute_enrichment_factor(labels, k) for k in cutoffs)
        per_target[target] = {"n_ligands": len(labels), "n_actives": int(labels.sum()), **dict(zip(columns, metrics))}

    result = {"n_targets": len(per_target), "per_target": per_target, "mean": {}, "median": {}}
    print(f"Evaluated {len(per_target)} of {df['Target_ID'].nunique()} targets")
    for name in columns:
        values = np.array([row[name] for row in per_target.values()])
        if np.isfinite(values).any():
            mean, median = float(np.nanmean(values)), float(np.nanmedian(values))
        else:
            mean = median = np.nan
        result["mean"][name], result["median"][name] = mean, median
        print(f"{name:<10} mean {mean:.4f}  median {median:.4f}")
    return result
