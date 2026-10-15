"""Profile distances, clustering, and descriptive stability diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score

COORDS = ["finite_frac", "nan_frac", "posinf_frac", "neginf_frac", "mean", "std", "q10", "q50", "q90"]


def profile_matrix(profiles: pd.DataFrame, ids: list[int], features: list[str]):
    data = profiles.query("side == 'X' and span == 'full'").pivot(
        index="batch_id", columns="feature", values=COORDS).reindex(index=ids)
    data.columns = [f"{stat}|{feature}" for stat, feature in data.columns]
    families = {f: [c for c in data.columns if c.rsplit("|", 1)[1] in names]
                for f, names in ((f, [n for n in features if _family(n) == f])
                                 for f in ("p", "v", "dp", "dv", "a"))}
    return data.to_numpy(float), list(data.columns), families


def _family(name: str) -> str:
    token = name.split("_")[-1]
    return token[:2] if token.startswith(("dp", "dv")) else ("a" if name.startswith("a") else token[0])


def scale_profiles(matrix: np.ndarray, columns: list[str], families: dict[str, list[str]]):
    med = np.nanmedian(matrix, axis=0)
    q25, q75 = np.nanquantile(matrix, [.25, .75], axis=0)
    iqr = q75 - q25
    sd = np.nanstd(matrix, axis=0, ddof=0)
    scale = np.where(iqr > 0, iqr, np.where(sd > 0, sd, np.nan))
    active = np.isfinite(matrix).all(axis=0) & np.isfinite(scale) & (scale > 0)
    reasons = []
    for j, col in enumerate(columns):
        reasons.append({"coordinate": col, "family": _family(col.rsplit("|", 1)[1]),
                        "scale": "iqr" if iqr[j] > 0 else ("sd_fallback" if sd[j] > 0 else "no_variation"),
                        "excluded_undefined": not np.isfinite(matrix[:, j]).all(),
                        "active": bool(active[j])})
    if not active.any():
        raise ValueError("no active profile coordinates")
    standardized = (matrix[:, active] - med[active]) / scale[active]
    active_columns = np.array(columns)[active]
    active_family = {fam: np.array([_family(c.rsplit("|", 1)[1]) == fam for c in active_columns])
                     for fam in families}
    if any(not mask.any() for mask in active_family.values()):
        raise ValueError("a family has no active profile coordinate")
    return standardized, active_columns.tolist(), reasons, active_family


def distances(z: np.ndarray, family_masks: dict[str, np.ndarray], omit: str | None = None):
    active = [(family, mask) for family, mask in family_masks.items() if family != omit]
    parts = [np.sqrt(np.mean((z[:, None, mask] - z[None, :, mask]) ** 2, axis=2))
             for _, mask in active]
    return np.mean(parts, axis=0)


def cluster(distance: np.ndarray, ids: list[int]):
    tree = linkage(squareform(distance, checks=True), method="average")
    curve = []
    labels_by_k = {}
    for k in range(2, 9):
        if k >= len(ids):
            continue
        labels = fcluster(tree, t=k, criterion="maxclust")
        if len(np.unique(labels)) != k:
            continue
        score = float(silhouette_score(distance, labels, metric="precomputed"))
        labels_by_k[k] = labels
        curve.append({"k": k, "mean_silhouette": score})
    best = max(curve, key=lambda row: (row["mean_silhouette"], -row["k"])) if curve else None
    if best is None or best["mean_silhouette"] <= 0:
        return curve, None, None, tree
    k = best["k"]
    return curve, k, labels_by_k[k], tree


def stability(z, family_masks, ids, labels, n=100, seed=1730):
    if labels is None:
        return [], []
    rng = np.random.default_rng(seed)
    target = np.asarray(labels)
    target_groups = np.unique(target)
    rows, matched_scores = [], {int(g): [] for g in target_groups}
    for run in range(n):
        chosen = np.sort(rng.choice(len(ids), size=int(.8 * len(ids)), replace=False))
        d = distances(z[chosen], family_masks)
        curve, k, labels_sub, _ = cluster(d, [ids[i] for i in chosen])
        if labels_sub is None:
            rows.append({"run": run, "partition_found": False, "k": None, "ari": np.nan})
            continue
        common_full = target[chosen]
        ari = float(adjusted_rand_score(common_full, labels_sub))
        rows.append({"run": run, "partition_found": True, "k": k, "ari": ari})
        sub_groups = np.unique(labels_sub)
        scores = np.zeros((len(target_groups), len(sub_groups)))
        for i, g in enumerate(target_groups):
            for j, h in enumerate(sub_groups):
                a, b = common_full == g, labels_sub == h
                union = np.count_nonzero(a | b)
                scores[i, j] = np.count_nonzero(a & b) / union if union else 0
        r, c = linear_sum_assignment(-scores)
        mapping = dict(zip(r, c))
        for i, group in enumerate(target_groups):
            if np.any(common_full == group):
                matched_scores[int(group)].append(float(scores[i, mapping[i]]) if i in mapping else 0.0)
    per_group = [{"cluster": group, "n_valid": len(vals),
                  "median_matched_jaccard": float(np.median(vals)) if vals else np.nan,
                  "q25": float(np.quantile(vals, .25)) if vals else np.nan,
                  "q75": float(np.quantile(vals, .75)) if vals else np.nan}
                 for group, vals in matched_scores.items()]
    return rows, per_group
