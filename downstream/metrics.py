"""Final-evaluation metrics, shared by `evaluate.py` and `linear_probe.py`.

Reorganized from the original analysis workflows. The implementation follows the manuscript's
raw-label convention (CN=0, MCI=0.5, AD=1), evaluates the available diagnostic class pairs,
and bootstraps the macro-AUC itself. Some historical notebook versions used inconsistent
filters on smoothed targets; this implementation uses explicit raw-label filters to avoid
that ambiguity. The authors confirmed the reported macro-AUC interval procedure. The
reorganized implementation has not been checked against the original saved predictions.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score

# (positive label, negative label) for each pairwise AD-diagnosis comparison.
# Raw label convention: healthy (CN) = 0, MCI = 0.5, AD = 1.
_AD_DIAGNOSIS_PAIRS = {
    "AD_CN": (1.0, 0.0),
    "AD_MCI": (1.0, 0.5),
    "MCI_CN": (0.5, 0.0),
}


def bootstrap_indices(n: int, rng: np.random.RandomState, groups=None) -> np.ndarray:
    """One bootstrap resample of row indices. With `groups` (e.g. participant IDs), whole groups
    are resampled with replacement and all their rows kept (cluster bootstrap), so repeated scans
    of one participant never count as independent observations."""
    if groups is None:
        return rng.randint(0, n, n)
    groups = np.asarray(groups)
    unique, inverse = np.unique(groups, return_inverse=True)
    rows_by_group = [np.flatnonzero(inverse == g) for g in range(len(unique))]
    picked = rng.randint(0, len(unique), len(unique))
    return np.concatenate([rows_by_group[g] for g in picked])


def bootstrap_ci(metric_fn, y_true, y_pred, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 42,
                 groups=None) -> dict:
    """`metric_fn(y_true, y_pred) -> float`, resampled `n_bootstrap` times with replacement.
    Mirrors the original repo's `add_bootstrap_CI` (`notebooks/confidence_interval.ipynb`,
    `notebooks/healthy_aging_evaluation.ipynb`): percentile-method CI, same defaults.
    Pass `groups` (participant IDs) for a participant-level bootstrap. Resamples where the metric
    is undefined (e.g. a single class for AUROC) are skipped.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.RandomState(seed)
    n = len(y_true)
    stats = []
    for _ in range(n_bootstrap):
        idx = bootstrap_indices(n, rng, groups)
        try:
            stats.append(metric_fn(y_true[idx], y_pred[idx]))
        except ValueError:
            continue
    return {
        "value": metric_fn(y_true, y_pred),
        "ci_lower": np.percentile(stats, (1 - ci) / 2 * 100),
        "ci_upper": np.percentile(stats, (1 + ci) / 2 * 100),
    }


def pairwise_ad_aucs(raw_label, prob_ad, n_bootstrap: int = 1000, groups=None) -> dict:
    """Three pairwise AD-diagnosis AUCs (AD-vs-CN, AD-vs-MCI, MCI-vs-CN) plus their macro
    average over available class pairs, each with a bootstrap CI. The macro interval is computed
    from the percentiles of the macro-AUC over common evaluation-set bootstrap resamples.
    Resamples lacking any of the class pairs present in the full evaluation set are skipped.
    `raw_label` is 0 (CN) / 0.5 (MCI) / 1 (AD);
    `prob_ad` is the predicted P(AD). See the module docstring for how this differs from the
    original notebooks' version.
    """
    raw_label, prob_ad = np.asarray(raw_label), np.asarray(prob_ad)
    results = {}
    for name, (pos, neg) in _AD_DIAGNOSIS_PAIRS.items():
        mask = (raw_label == pos) | (raw_label == neg)
        y_true = (raw_label[mask] == pos).astype(int)
        # Some external cohorts (e.g., MIRIAD) do not include all three diagnosis groups.
        if len(np.unique(y_true)) < 2:
            continue
        g = None if groups is None else np.asarray(groups)[mask]
        results[name] = bootstrap_ci(roc_auc_score, y_true, prob_ad[mask], n_bootstrap, groups=g)
    if not results:
        raise ValueError("AUROC requires at least two available diagnostic groups")
    # Use the same resampled evaluation rows for all available class pairs. In particular,
    # do not average marginal confidence limits: that would ignore dependence between AUCs.
    available_pairs = [_AD_DIAGNOSIS_PAIRS[name] for name in results]

    def macro_auc(labels, predictions):
        pair_aucs = []
        for pos, neg in available_pairs:
            mask = (labels == pos) | (labels == neg)
            binary = (labels[mask] == pos).astype(int)
            if len(np.unique(binary)) < 2:
                raise ValueError("Bootstrap resample is missing a diagnostic class")
            pair_aucs.append(roc_auc_score(binary, predictions[mask]))
        return float(np.mean(pair_aucs))

    results["macro"] = bootstrap_ci(
        macro_auc, raw_label, prob_ad, n_bootstrap, groups=groups
    )
    return results


def regression_metrics(y_true, y_pred, n_bootstrap: int = 1000, groups=None) -> dict:
    """Pearson correlation + MAE + MSE, each with a bootstrap CI -- matches
    `notebooks/healthy_aging_evaluation.ipynb` (used for age estimation)."""
    pearson_r = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    return {
        "pearson_r": bootstrap_ci(pearson_r, y_true, y_pred, n_bootstrap, groups=groups),
        "mae": bootstrap_ci(mean_absolute_error, y_true, y_pred, n_bootstrap, groups=groups),
        "mse": bootstrap_ci(mean_squared_error, y_true, y_pred, n_bootstrap, groups=groups),
    }


def format_result(result: dict) -> str:
    return f"{result['value']:.4f} ({result['ci_lower']:.4f}, {result['ci_upper']:.4f})"
