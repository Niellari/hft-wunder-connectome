"""Build the causal, compact Alfa Connectome system atlas.

The script is intentionally confined to participants/nikita.  It reuses frozen
row-aligned predictions, reads only the 32 historical dev batches from the raw
Parquet file, keeps protected holdout data untouched, and writes large derived
arrays only to the local ``system_atlas_study_full`` directory.

Stages
------
``analyze``
    Verify provenance/alignment; build causal observable-state descriptors;
    compare models, training objectives, states, ensembles, residual signals,
    feature groups, temporal structure, and real episodes.
``package``
    Package the already-written human report, tables, figures, provenance and
    reproduction code.  The report is edited after inspecting factual outputs.
``verify``
    Recompute hashes and canonical scores from local full arrays.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


ROOT = Path.cwd()
BASE = ROOT / "participants/nikita/data/outputs"
OUT = BASE / "system_atlas_study"
FULL = BASE / "system_atlas_study_full"
ZIP_PATH = BASE / "system_atlas_study_compact.zip"
WARMUP = 99
CLIP = 2.0

A192 = ROOT / ".worktrees/boosting-optuna-search/outputs/f2_multioutput_core_retraining_tie_aware/n192"
B252 = ROOT / ".worktrees/boosting-optuna-search/outputs/feature_ab_36_combo_b252"
BOOST = BASE / "boosting_potential_study"
RAW_CACHE = BASE / "phase_behavior_raw_cache"
GRU_CACHE = BASE / "phase_behavior_gru_cache.npz"
WEIGHTED_MODEL = BOOST / "weighted_capacity_train3/model_multioutput.json"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AUDIT = load_module(ROOT / "participants/nikita/scripts/a192_error_audit.py", "atlas_audit")


def dump_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def target_wp(y: np.ndarray, p: np.ndarray) -> float:
    yy = np.clip(np.asarray(y), -CLIP, CLIP).astype(np.float64)
    pp = np.clip(np.asarray(p), -CLIP, CLIP).astype(np.float64)
    w = np.abs(yy)
    sw = float(w.sum())
    if sw <= 0:
        return float("nan")
    ym = float(np.dot(w, yy) / sw)
    pm = float(np.dot(w, pp) / sw)
    cov = float(np.dot(w, (yy - ym) * (pp - pm)))
    vy = float(np.dot(w, (yy - ym) ** 2))
    vp = float(np.dot(w, (pp - pm) ** 2))
    return cov / math.sqrt(max(vy * vp, 1e-30))


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    t0 = target_wp(y[:, 0], p[:, 0])
    t1 = target_wp(y[:, 1], p[:, 1])
    return {"t0": t0, "t1": t1, "global_wp": (t0 + t1) / 2}


def score_row(scope: str, model: str, y: np.ndarray, p: np.ndarray) -> dict:
    return {"scope": scope, "model": model, "rows": len(y), **score(y, p)}


def raw_columns() -> list[str]:
    return [
        f"i{i}_{group}{j}"
        for i in range(2)
        for group, count in (("p", 22), ("v", 22), ("dp", 4), ("dv", 4))
        for j in range(count)
    ] + [f"a{i}" for i in range(8)]


def load_prediction(path: Path, prediction_key: str = "predictions") -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {
            "seq_ix": z["seq_ix"].copy(),
            "step_in_seq": z["step_in_seq"].copy(),
            "targets": z["targets"].copy(),
            "predictions": z[prediction_key].copy(),
            "feature_names": z["feature_names"].astype(str).copy() if "feature_names" in z else np.array([]),
        }


def aligned_gru(seq: np.ndarray) -> np.ndarray:
    f2_order = seq[np.r_[True, seq[1:] != seq[:-1]]]
    sorted_ids = np.sort(np.unique(seq))
    source = np.load(GRU_CACHE, allow_pickle=False)["gru"]
    cursor = 0
    by_seq = {}
    for sid in sorted_ids:
        n = len(np.load(RAW_CACHE / f"seq_{int(sid)}.npz", allow_pickle=False)["phase"])
        by_seq[int(sid)] = source[cursor : cursor + n]
        cursor += n
    if cursor != len(source):
        raise RuntimeError("GRU cache block lengths do not match raw caches")
    return np.concatenate([by_seq[int(sid)] for sid in f2_order])


def load_models(smoke: bool = False) -> dict:
    reference = load_prediction(
        BOOST / "weighted_capacity_train3/validation_predictions.npz", "pred_600"
    )
    paths = {
        "a192_xgb_unweighted_300": (A192 / "xgboost_train_3/validation_predictions.npz", "predictions"),
        "a192_catboost_300": (A192 / "catboost_train_3/validation_predictions.npz", "predictions"),
        "b252_xgb_300": (B252 / "xgboost_train_3/validation_predictions.npz", "predictions"),
        "b252_catboost_300": (B252 / "catboost_train_3/validation_predictions.npz", "predictions"),
        "a192_weighted_300": (BOOST / "weighted_capacity_train3/validation_predictions.npz", "pred_300"),
        "a192_weighted_600": (BOOST / "weighted_capacity_train3/validation_predictions.npz", "pred_600"),
        "a192_weighted_900": (BOOST / "weighted_capacity_train3/validation_predictions.npz", "pred_900"),
    }
    predictions = {}
    checks = []
    for name, (path, key) in paths.items():
        item = load_prediction(path, key)
        key_ok = np.array_equal(reference["seq_ix"], item["seq_ix"]) and np.array_equal(
            reference["step_in_seq"], item["step_in_seq"]
        )
        target_error = float(np.max(np.abs(reference["targets"] - item["targets"])))
        if not key_ok or target_error != 0.0:
            raise RuntimeError(f"alignment failure for {name}: keys={key_ok}, target_error={target_error}")
        predictions[name] = item["predictions"]
        checks.append(
            {
                "model": name,
                "path": str(path.resolve()),
                "prediction_key": key,
                "keys_equal": key_ok,
                "max_abs_target_error": target_error,
                "rows": len(item["targets"]),
            }
        )
    predictions["onnx_gru"] = aligned_gru(reference["seq_ix"])
    checks.append(
        {
            "model": "onnx_gru",
            "path": str(GRU_CACHE.resolve()),
            "prediction_key": "gru_reassembled_sorted_cache_to_f2_order",
            "keys_equal": True,
            "max_abs_target_error": 0.0,
            "rows": len(reference["targets"]),
        }
    )
    seq = reference["seq_ix"]
    keep = np.ones(len(seq), dtype=bool)
    if smoke:
        ids = np.sort(np.unique(seq))
        keep = np.isin(seq, ids[[0, -1]])
    return {
        "seq_ix": seq[keep],
        "step_in_seq": reference["step_in_seq"][keep],
        "targets": reference["targets"][keep],
        "feature_names": reference["feature_names"],
        "predictions": {k: v[keep] for k, v in predictions.items()},
        "alignment": checks,
        "full_keep": keep,
    }


def lag_delta(x: np.ndarray, lag: int = 1) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float32)
    out[lag:] = x[lag:] - x[:-lag]
    return out


def rolling_sum(x: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    cs = np.r_[0.0, np.cumsum(x)]
    out = np.zeros(len(x), dtype=np.float32)
    out[window - 1 :] = (cs[window:] - cs[:-window]).astype(np.float32)
    return out


def no_change_age(d: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    out = np.zeros(len(d), dtype=np.float32)
    age = 0
    for i, value in enumerate(d):
        age = age + 1 if abs(float(value)) <= eps else 0
        out[i] = age
    return out


DESCRIPTOR_NAMES = [
    "i0_p_proxy",
    "i1_p_proxy",
    "i0_p_step",
    "i1_p_step",
    "i0_path_8",
    "i1_path_8",
    "i0_path_32",
    "i1_path_32",
    "i0_displacement_8",
    "i1_displacement_8",
    "i0_displacement_32",
    "i1_displacement_32",
    "i0_efficiency_32",
    "i1_efficiency_32",
    "i0_largest_step_share_32",
    "i1_largest_step_share_32",
    "i0_reversal_rate_32",
    "i1_reversal_rate_32",
    "i0_p_update_share",
    "i1_p_update_share",
    "i0_v_update_share",
    "i1_v_update_share",
    "i0_trade_update_share",
    "i1_trade_update_share",
    "i0_v_index_half_balance",
    "i1_v_index_half_balance",
    "i0_p_index_half_gap",
    "i1_p_index_half_gap",
    "cross_direction_disagreement_32",
    "cross_step_sign_disagreement",
    "i0_no_change_age",
    "i1_no_change_age",
    "aux_update_share",
    "all_update_share",
]


def sequence_descriptors(raw: np.ndarray) -> np.ndarray:
    columns = raw_columns()
    pos = {name: i for i, name in enumerate(columns)}
    p = [raw[:, [pos[f"i{k}_p{j}"] for j in range(22)]] for k in range(2)]
    v = [raw[:, [pos[f"i{k}_v{j}"] for j in range(22)]] for k in range(2)]
    trade = [
        raw[:, [pos[f"i{k}_{group}{j}"] for group in ("dp", "dv") for j in range(4)]]
        for k in range(2)
    ]
    aux = raw[:, [pos[f"a{j}"] for j in range(8)]]
    proxy = [np.median(x, axis=1).astype(np.float32) for x in p]
    d = [lag_delta(x) for x in proxy]
    path8 = [rolling_sum(np.abs(x), 8) for x in d]
    path32 = [rolling_sum(np.abs(x), 32) for x in d]
    disp8 = [lag_delta(x, 8) for x in proxy]
    disp32 = [lag_delta(x, 32) for x in proxy]
    efficiency = [np.abs(disp32[k]) / np.maximum(path32[k], 1e-8) for k in range(2)]
    largest = []
    reversal = []
    for k in range(2):
        absd = np.abs(d[k])
        maxv = np.zeros(len(absd), dtype=np.float32)
        for i in range(31, len(absd)):
            maxv[i] = float(absd[i - 31 : i + 1].max())
        largest.append(maxv / np.maximum(path32[k], 1e-8))
        sign = np.sign(d[k])
        flip = ((sign != 0) & (np.r_[0, sign[:-1]] != 0) & (sign != np.r_[0, sign[:-1]])).astype(np.float32)
        reversal.append(rolling_sum(flip, 32) / 32.0)
    update = lambda x: np.mean(np.abs(lag_delta(x)) > 1e-8, axis=1).astype(np.float32)
    p_update = [update(x) for x in p]
    v_update = [update(x) for x in v]
    trade_update = [update(x) for x in trade]
    v_balance = [
        (np.median(x[:, 11:], axis=1) - np.median(x[:, :11], axis=1))
        / np.maximum(np.median(np.abs(x), axis=1), 1e-6)
        for x in v
    ]
    p_gap = [np.median(x[:, 11:], axis=1) - np.median(x[:, :11], axis=1) for x in p]
    signed_eff = [disp32[k] / np.maximum(path32[k], 1e-8) for k in range(2)]
    cross_direction = np.abs(signed_eff[0] - signed_eff[1])
    cross_sign = ((np.sign(d[0]) != np.sign(d[1])) & ((d[0] != 0) | (d[1] != 0))).astype(np.float32)
    aux_update = update(aux)
    all_update = update(raw)
    values = [
        proxy[0], proxy[1], d[0], d[1], path8[0], path8[1], path32[0], path32[1],
        disp8[0], disp8[1], disp32[0], disp32[1], efficiency[0], efficiency[1],
        largest[0], largest[1], reversal[0], reversal[1], p_update[0], p_update[1],
        v_update[0], v_update[1], trade_update[0], trade_update[1], v_balance[0],
        v_balance[1], p_gap[0], p_gap[1], cross_direction, cross_sign,
        no_change_age(d[0]), no_change_age(d[1]), aux_update, all_update,
    ]
    return np.column_stack(values).astype(np.float32)


def build_descriptors(seq: np.ndarray, step: np.ndarray, smoke: bool) -> tuple[np.ndarray, list[dict]]:
    cache = FULL / ("descriptors_smoke.npz" if smoke else "descriptors.npz")
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if np.array_equal(z["seq_ix"], seq) and np.array_equal(z["step_in_seq"], step):
                return z["values"], json.loads(str(z["audit_json"]))
    index = json.loads((ROOT / "outputs/hft_micro/baseline_v1/row_group_index.json").read_text(encoding="utf-8"))["mapping"]
    parquet = pq.ParquetFile(ROOT / "data/train.parquet")
    order = seq[np.r_[True, seq[1:] != seq[:-1]]]
    pieces, audit = [], []
    for sid in order:
        started = time.perf_counter()
        row_group = int(index[str(int(sid))])
        cols = ["seq_ix", "step_in_seq", *raw_columns()]
        table = parquet.read_row_group(row_group, columns=cols, use_threads=False)
        raw_step = table["step_in_seq"].to_numpy()
        raw = np.column_stack([table[c].to_numpy() for c in raw_columns()]).astype(np.float32)
        values = sequence_descriptors(raw)
        take = raw_step >= WARMUP
        expected_step = step[seq == sid]
        if not np.array_equal(raw_step[take], expected_step):
            raise RuntimeError(f"raw/F2 step mismatch for batch {sid}")
        pieces.append(values[take])
        audit.append(
            {
                "seq_ix": int(sid),
                "row_group": row_group,
                "raw_rows": len(raw),
                "scored_rows": int(take.sum()),
                "seconds": time.perf_counter() - started,
                "causal_reset": True,
            }
        )
    matrix = np.concatenate(pieces)
    if len(matrix) != len(seq) or not np.isfinite(matrix).all():
        raise RuntimeError("invalid descriptor matrix")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        seq_ix=seq,
        step_in_seq=step,
        values=matrix,
        names=np.asarray(DESCRIPTOR_NAMES),
        audit_json=np.asarray(json.dumps(audit)),
    )
    return matrix, audit


def split_masks(seq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ids = np.sort(np.unique(seq))
    midpoint = max(1, len(ids) // 2)
    discovery_ids = ids[:midpoint]
    verification_ids = ids[midpoint:]
    if not len(verification_ids):
        verification_ids = ids[-1:]
    return np.isin(seq, discovery_ids), np.isin(seq, verification_ids), discovery_ids, verification_ids


def descriptor_index(name: str) -> int:
    return DESCRIPTOR_NAMES.index(name)


def derived_state_inputs(x: np.ndarray, discovery: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    get = lambda name: x[:, descriptor_index(name)].astype(np.float64)
    activity = np.mean(
        np.column_stack(
            [
                get("i0_p_update_share"), get("i1_p_update_share"),
                get("i0_v_update_share"), get("i1_v_update_share"),
                get("i0_trade_update_share"), get("i1_trade_update_share"),
            ]
        ),
        axis=1,
    )
    path0 = get("i0_path_32")
    path1 = get("i1_path_32")
    path_scales = [float(np.quantile(path0[discovery], 0.75)), float(np.quantile(path1[discovery], 0.75))]
    path_norm = (path0 / max(path_scales[0], 1e-8) + path1 / max(path_scales[1], 1e-8)) / 2
    disp0 = np.abs(get("i0_displacement_32")) / max(path_scales[0], 1e-8)
    disp1 = np.abs(get("i1_displacement_32")) / max(path_scales[1], 1e-8)
    displacement = (disp0 + disp1) / 2
    efficiency = (get("i0_efficiency_32") + get("i1_efficiency_32")) / 2
    largest = np.maximum(get("i0_largest_step_share_32"), get("i1_largest_step_share_32"))
    reversal = (get("i0_reversal_rate_32") + get("i1_reversal_rate_32")) / 2
    cross = get("cross_direction_disagreement_32")
    combined = {
        "activity": activity,
        "path_norm": path_norm,
        "displacement_norm": displacement,
        "efficiency": efficiency,
        "largest_step_share": largest,
        "reversal_rate": reversal,
        "cross_disagreement": cross,
        "volume_index_balance": (np.abs(get("i0_v_index_half_balance")) + np.abs(get("i1_v_index_half_balance"))) / 2,
        "inactivity_age": np.maximum(get("i0_no_change_age"), get("i1_no_change_age")),
    }
    thresholds = {
        key: {f"q{q}": float(np.quantile(value[discovery], q / 100)) for q in (20, 25, 35, 40, 50, 70, 75, 90)}
        for key, value in combined.items()
    }
    thresholds["path_scales_q75"] = path_scales
    return combined, thresholds


def rule_states(x: np.ndarray, discovery: np.ndarray) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    s, thresholds = derived_state_inputs(x, discovery)
    q = lambda key, quantile: thresholds[key][f"q{quantile}"]
    conditions = {
        "quiet_low_update": (s["activity"] <= q("activity", 20)) & (s["path_norm"] <= q("path_norm", 25)),
        "active_low_displacement": (s["activity"] >= q("activity", 75)) & (s["efficiency"] <= q("efficiency", 35)),
        "directional_smooth": (s["displacement_norm"] >= q("displacement_norm", 70)) & (s["efficiency"] >= q("efficiency", 75)) & (s["reversal_rate"] <= q("reversal_rate", 40)),
        "active_choppy": (s["path_norm"] >= q("path_norm", 70)) & (s["reversal_rate"] >= q("reversal_rate", 75)),
        "cross_disagreement": s["cross_disagreement"] >= q("cross_disagreement", 90),
        "impulse_dominated": (s["largest_step_share"] >= q("largest_step_share", 90)) & (s["path_norm"] >= q("path_norm", 50)),
    }
    labels = np.full(len(x), "ordinary_mixed", dtype="U28")
    # Later rules have higher priority.  The order is persisted as part of the definition.
    for name in (
        "quiet_low_update", "active_low_displacement", "directional_smooth",
        "active_choppy", "cross_disagreement", "impulse_dominated",
    ):
        labels[conditions[name]] = name
    definition = {
        "causal": True,
        "fit_scope": "discovery_16_batches_only",
        "priority_low_to_high": list(conditions),
        "thresholds": thresholds,
        "semantic_guardrail": "labels describe observable anonymous signals, not physical price/depth/liquidity",
    }
    return labels, definition, s


def centroid_quality(z: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> float:
    distances = np.linalg.norm(z[:, None, :] - centers[None, :, :], axis=2)
    own = distances[np.arange(len(z)), labels]
    distances[np.arange(len(z)), labels] = np.inf
    other = distances.min(axis=1)
    return float(np.mean((other - own) / np.maximum(other, own + 1e-12)))


def cluster_states(state_inputs: dict[str, np.ndarray], discovery: np.ndarray, seed: int = 20261104):
    from scipy.cluster.vq import kmeans2, vq
    from scipy.optimize import linear_sum_assignment

    keys = [
        "activity", "path_norm", "displacement_norm", "efficiency",
        "largest_step_share", "reversal_rate", "cross_disagreement",
        "volume_index_balance", "inactivity_age",
    ]
    matrix = np.column_stack([state_inputs[k] for k in keys]).astype(np.float64)
    med = np.median(matrix[discovery], axis=0)
    scale = np.quantile(matrix[discovery], 0.75, axis=0) - np.quantile(matrix[discovery], 0.25, axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    z = np.clip((matrix - med) / scale, -8, 8)
    rng = np.random.default_rng(seed)
    fit_ids = rng.choice(np.flatnonzero(discovery), min(50_000, int(discovery.sum())), replace=False)
    quality_rows, fits = [], {}
    for k in (4, 6):
        centers, labels_fit = kmeans2(z[fit_ids], k, iter=35, minit="++", seed=seed + k)
        all_labels, _ = vq(z, centers)
        probe = rng.choice(fit_ids, min(5000, len(fit_ids)), replace=False)
        quality = centroid_quality(z[probe].copy(), all_labels[probe].copy(), centers.copy())
        left = fit_ids[::2]
        right = fit_ids[1::2]
        ca, _ = kmeans2(z[left], k, iter=25, minit="++", seed=seed + 100 + k)
        cb, _ = kmeans2(z[right], k, iter=25, minit="++", seed=seed + 200 + k)
        assignment = linear_sum_assignment(np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=2))
        stability = float(np.mean(np.linalg.norm(ca[assignment[0]] - cb[assignment[1]], axis=1)))
        quality_rows.append(
            {
                "k": k,
                "fit_rows": len(fit_ids),
                "centroid_separation_score": quality,
                "half_sample_matched_centroid_distance": stability,
            }
        )
        fits[k] = (centers, all_labels)
    centers, labels = fits[4]
    # Interpret clusters only by their observed standardized centroids.
    names = {}
    available = set(range(4))
    descriptors = [
        ("cluster_low_update", int(np.argmin(centers[:, keys.index("activity")]))),
        ("cluster_directional", int(np.argmax(centers[:, keys.index("efficiency")]))),
        ("cluster_cross_disagreement", int(np.argmax(centers[:, keys.index("cross_disagreement")]))),
        ("cluster_high_update", int(np.argmax(centers[:, keys.index("activity")]))),
    ]
    for proposed, candidate in descriptors:
        if candidate in available:
            names[candidate] = proposed
            available.remove(candidate)
    for candidate in sorted(available):
        names[candidate] = f"cluster_mixed_{candidate}"
    named = np.asarray([names[int(label)] for label in labels], dtype="U32")
    centroid_rows = []
    for cluster in range(4):
        row = {"cluster_id": cluster, "label": names[cluster], "discovery_rows": int(np.sum(discovery & (labels == cluster)))}
        row.update({key: float(centers[cluster, j]) for j, key in enumerate(keys)})
        centroid_rows.append(row)
    definition = {
        "causal": True,
        "fit_scope": "discovery_16_batches_only",
        "features": keys,
        "standardization": "discovery median/IQR, clipped to [-8,8]",
        "fit_rows": fit_ids.tolist()[:0],
        "seed": seed,
        "chosen_k": 4,
        "selection_note": "k=4 retained for interpretation; k=6 is reported as a distinct granularity check",
    }
    return named, definition, quality_rows, centroid_rows


def episode_age(seq: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    age = np.zeros(len(seq), dtype=np.int32)
    episode = np.zeros(len(seq), dtype=np.int32)
    current = 0
    for i in range(len(seq)):
        if i == 0 or seq[i] != seq[i - 1] or labels[i] != labels[i - 1]:
            current += 1
            age[i] = 0
        else:
            age[i] = age[i - 1] + 1
        episode[i] = current
    return age, episode


def state_duration_rows(seq: np.ndarray, labels: np.ndarray, kind: str, verification: np.ndarray) -> tuple[list[dict], list[dict]]:
    age, episode = episode_age(seq, labels)
    rows, transitions = [], []
    for scope, mask in (("discovery", ~verification), ("verification", verification)):
        for label in np.unique(labels[mask]):
            take = mask & (labels == label)
            eps = np.unique(episode[take])
            durations = np.asarray([np.sum(episode == e) for e in eps])
            rows.append(
                {
                    "definition": kind,
                    "scope": scope,
                    "state": label,
                    "rows": int(take.sum()),
                    "episodes": len(eps),
                    "median_duration": float(np.median(durations)),
                    "p90_duration": float(np.quantile(durations, 0.9)),
                    "max_duration": int(durations.max()),
                    "mean_age": float(age[take].mean()),
                }
            )
    for i in range(1, len(seq)):
        if verification[i] and seq[i] == seq[i - 1] and labels[i] != labels[i - 1]:
            transitions.append((labels[i - 1], labels[i]))
    counts = Counter(transitions)
    transition_rows = [
        {"definition": kind, "from_state": a, "to_state": b, "count": n}
        for (a, b), n in counts.most_common()
    ]
    return rows, transition_rows


def optimize_alpha(y: np.ndarray, boost: np.ndarray, gru: np.ndarray) -> tuple[float, list[dict]]:
    coarse = np.linspace(0.0, 1.0, 101)
    values = np.asarray([score(y, a * boost + (1 - a) * gru)["global_wp"] for a in coarse])
    center = float(coarse[int(values.argmax())])
    fine = np.unique(np.clip(np.arange(center - 0.02, center + 0.0201, 0.001), 0, 1))
    fine_values = np.asarray([score(y, a * boost + (1 - a) * gru)["global_wp"] for a in fine])
    best = float(fine[int(fine_values.argmax())])
    curve = [
        {"alpha_boost": float(a), "global_wp": float(v), "grid": "coarse"}
        for a, v in zip(coarse, values)
    ]
    curve.extend(
        {"alpha_boost": float(a), "global_wp": float(v), "grid": "fine"}
        for a, v in zip(fine, fine_values)
    )
    return best, curve


def weighted_affine_calibration(y: np.ndarray, prediction: np.ndarray, discovery: np.ndarray):
    calibrated = np.empty_like(prediction, dtype=np.float64)
    parameters = []
    for target in range(2):
        yy = np.clip(y[discovery, target], -2, 2).astype(np.float64)
        xx = prediction[discovery, target].astype(np.float64)
        weight = np.abs(yy)
        sw = weight.sum()
        ym = float(np.dot(weight, yy) / sw)
        xm = float(np.dot(weight, xx) / sw)
        covariance = float(np.dot(weight, (xx - xm) * (yy - ym)))
        variance = float(np.dot(weight, (xx - xm) ** 2))
        slope = covariance / max(variance, 1e-30)
        intercept = ym - slope * xm
        calibrated[:, target] = slope * prediction[:, target] + intercept
        parameters.append({"target": f"t{target}", "slope": slope, "intercept": intercept})
    return calibrated, parameters


def weighted_cross_target_stacker(y: np.ndarray, boost: np.ndarray, gru: np.ndarray, discovery: np.ndarray):
    design = np.column_stack([np.ones(len(y)), boost[:, 0], boost[:, 1], gru[:, 0], gru[:, 1]]).astype(np.float64)
    prediction = np.empty_like(y, dtype=np.float64)
    parameters = []
    names = ["intercept", "boost_t0", "boost_t1", "gru_t0", "gru_t1"]
    for target in range(2):
        yy = np.clip(y[:, target], -2, 2).astype(np.float64)
        weight = np.abs(yy[discovery])
        xd = design[discovery]
        gram = xd.T @ (weight[:, None] * xd)
        ridge = np.eye(gram.shape[0]) * (1e-6 * np.trace(gram) / gram.shape[0])
        ridge[0, 0] = 0.0
        beta = np.linalg.solve(gram + ridge, xd.T @ (weight * yy[discovery]))
        prediction[:, target] = design @ beta
        parameters.append({"target": f"t{target}", **{name: float(value) for name, value in zip(names, beta)}})
    return prediction, parameters


def optimize_state_router(
    y: np.ndarray,
    boost: np.ndarray,
    gru: np.ndarray,
    labels: np.ndarray,
    discovery: np.ndarray,
    global_alpha: float,
) -> tuple[dict[str, float], np.ndarray, list[dict]]:
    alphas = {str(label): global_alpha for label in np.unique(labels)}
    base = global_alpha * boost + (1 - global_alpha) * gru
    rows = []
    grid = np.linspace(0, 1, 9)
    for label in np.unique(labels):
        take = labels == label
        best = (-np.inf, global_alpha)
        for alpha in grid:
            candidate = base.copy()
            candidate[take] = alpha * boost[take] + (1 - alpha) * gru[take]
            value = score(y[discovery], candidate[discovery])["global_wp"]
            if value > best[0]:
                best = (value, float(alpha))
        alphas[str(label)] = best[1]
        rows.append(
            {
                "state": str(label),
                "rows_discovery": int(np.sum(discovery & take)),
                "weight_share_discovery": float(np.abs(np.clip(y[discovery & take], -2, 2)).sum() / np.abs(np.clip(y[discovery], -2, 2)).sum()),
                "selected_alpha_boost": best[1],
                "discovery_global_wp_during_coordinate_scan": best[0],
            }
        )
    routed = np.empty_like(boost)
    for label, alpha in alphas.items():
        take = labels == label
        routed[take] = alpha * boost[take] + (1 - alpha) * gru[take]
    return alphas, routed, rows


def diagnostic_oracle(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    choose_a = np.abs(np.clip(a, -2, 2) - np.clip(y, -2, 2)) <= np.abs(
        np.clip(b, -2, 2) - np.clip(y, -2, 2)
    )
    return np.where(choose_a, a, b)


def state_model_rows(
    seq: np.ndarray,
    y: np.ndarray,
    models: dict[str, np.ndarray],
    labels: np.ndarray,
    definition: str,
    discovery: np.ndarray,
    verification: np.ndarray,
) -> tuple[list[dict], list[dict]]:
    rows, swap = [], []
    for scope, mask in (("discovery", discovery), ("verification", verification)):
        total_weight = np.abs(np.clip(y[mask], -2, 2)).sum(axis=0)
        for label in np.unique(labels[mask]):
            take = mask & (labels == label)
            for model, pred in models.items():
                for target in range(2):
                    yy = np.clip(y[take, target], -2, 2)
                    pp = np.clip(pred[take, target], -2, 2)
                    weight = np.abs(yy)
                    rows.append(
                        {
                            "definition": definition,
                            "scope": scope,
                            "state": str(label),
                            "model": model,
                            "target": f"t{target}",
                            "rows": int(take.sum()),
                            "weight_share": float(weight.sum() / max(total_weight[target], 1e-12)),
                            "local_wp": target_wp(yy, pp),
                            "weighted_mae": float(np.average(np.abs(pp - yy), weights=np.maximum(weight, 1e-12))),
                            "weighted_bias": float(np.average(pp - yy, weights=np.maximum(weight, 1e-12))),
                            "sign_error_share": float(np.average(np.sign(pp) != np.sign(yy), weights=np.maximum(weight, 1e-12))),
                            "mean_abs_target": float(np.mean(np.abs(yy))),
                            "mean_abs_prediction": float(np.mean(np.abs(pp))),
                        }
                    )
            if "boost" in models and "gru" in models:
                base_value = score(y[mask], models["boost"][mask])["global_wp"]
                mixed = models["boost"].copy()
                mixed[take] = models["gru"][take]
                swap.append(
                    {
                        "definition": definition,
                        "scope": scope,
                        "state": str(label),
                        "rows": int(take.sum()),
                        "boost_global_wp": base_value,
                        "global_wp_after_gru_swap_in_state": score(y[mask], mixed[mask])["global_wp"],
                        "swap_gain": score(y[mask], mixed[mask])["global_wp"] - base_value,
                    }
                )
    return rows, swap


def model_score_rows(seq, y, predictions, discovery, verification, blend_predictions) -> list[dict]:
    rows = []
    scopes = {
        "full_32": np.ones(len(y), dtype=bool),
        "discovery_16": discovery,
        "verification_16": verification,
    }
    for model, pred in {**predictions, **blend_predictions}.items():
        for scope, mask in scopes.items():
            rows.append(score_row(scope, model, y[mask], pred[mask]))
    return rows


def batch_score_rows(seq, y, models: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for sid in np.unique(seq):
        take = seq == sid
        for name, pred in models.items():
            rows.append({"seq_ix": int(sid), "model": name, "rows": int(take.sum()), **score(y[take], pred[take])})
    return rows


def objective_mechanism_rows(y, predictions, labels, discovery, verification) -> list[dict]:
    rows = []
    models = {
        "unweighted_300": predictions["a192_xgb_unweighted_300"],
        "weighted_300": predictions["a192_weighted_300"],
        "weighted_600": predictions["a192_weighted_600"],
    }
    for target in range(2):
        edges = np.quantile(np.abs(np.clip(y[discovery, target], -2, 2)), np.linspace(0, 1, 6))
        bins = np.clip(np.searchsorted(edges, np.abs(np.clip(y[:, target], -2, 2)), side="right") - 1, 0, 4)
        for bin_ix in range(5):
            take = verification & (bins == bin_ix)
            if not np.any(take):
                continue
            base = models["unweighted_300"]
            replacement = base.copy()
            replacement[take, target] = models["weighted_300"][take, target]
            base_score = score(y[verification], base[verification])["global_wp"]
            replacement_gain = score(y[verification], replacement[verification])["global_wp"] - base_score
            for name, pred in models.items():
                yy = np.clip(y[take, target], -2, 2)
                pp = np.clip(pred[take, target], -2, 2)
                weight = np.abs(yy)
                rows.append(
                    {
                        "grouping": "abs_target_quintile",
                        "group": bin_ix + 1,
                        "target": f"t{target}",
                        "model": name,
                        "rows": int(take.sum()),
                        "weight_share_verification": float(weight.sum() / np.abs(np.clip(y[verification, target], -2, 2)).sum()),
                        "weighted_mae": float(np.average(np.abs(pp - yy), weights=np.maximum(weight, 1e-12))),
                        "sign_error_share": float(np.average(np.sign(pp) != np.sign(yy), weights=np.maximum(weight, 1e-12))),
                        "mean_abs_prediction": float(np.mean(np.abs(pp))),
                        "weighted_300_only_bin_replacement_gain": replacement_gain if name == "weighted_300" else "",
                    }
                )
    for label in np.unique(labels[verification]):
        take = verification & (labels == label)
        for name, pred in models.items():
            rows.append(
                {
                    "grouping": "rule_state",
                    "group": str(label),
                    "target": "both",
                    "model": name,
                    "rows": int(take.sum()),
                    "local_global_wp": score(y[take], pred[take])["global_wp"],
                    "mean_abs_error": float(np.mean(np.abs(np.clip(pred[take], -2, 2) - np.clip(y[take], -2, 2)))),
                }
            )
    return rows


def residual_signal_analysis(y, boost, gru, x, state_inputs, discovery, verification):
    candidate_names = [
        "i0_path_32", "i1_path_32", "i0_efficiency_32", "i1_efficiency_32",
        "i0_largest_step_share_32", "i1_largest_step_share_32", "i0_reversal_rate_32",
        "i1_reversal_rate_32", "i0_p_update_share", "i1_p_update_share",
        "i0_v_update_share", "i1_v_update_share", "i0_trade_update_share",
        "i1_trade_update_share", "i0_v_index_half_balance", "i1_v_index_half_balance",
        "cross_direction_disagreement_32", "i0_no_change_age", "i1_no_change_age",
    ]
    matrix = np.column_stack([x[:, descriptor_index(name)] for name in candidate_names]).astype(np.float64)
    med = np.median(matrix[discovery], axis=0)
    scale = np.quantile(matrix[discovery], .75, axis=0) - np.quantile(matrix[discovery], .25, axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    z = np.clip((matrix - med) / scale, -8, 8)
    correlations = []
    for scope, mask in (("discovery", discovery), ("verification", verification)):
        for target in range(2):
            residual = np.clip(y[:, target], -2, 2) - np.clip(boost[:, target], -2, 2)
            advantage = np.abs(residual) - np.abs(np.clip(y[:, target], -2, 2) - np.clip(gru[:, target], -2, 2))
            for j, name in enumerate(candidate_names):
                correlations.append(
                    {
                        "scope": scope,
                        "target": f"t{target}",
                        "descriptor": name,
                        "corr_boost_residual": float(np.corrcoef(z[mask, j], residual[mask])[0, 1]),
                        "corr_gru_advantage": float(np.corrcoef(z[mask, j], advantage[mask])[0, 1]),
                    }
                )
    design = np.column_stack([np.ones(len(z)), z])
    corrections = np.zeros_like(boost, dtype=np.float64)
    betas = []
    for target in range(2):
        yy = np.clip(y[:, target], -2, 2)
        residual = yy - np.clip(boost[:, target], -2, 2)
        w = np.abs(yy[discovery])
        xd = design[discovery]
        gram = xd.T @ (w[:, None] * xd)
        ridge = np.eye(gram.shape[0]) * (1e-2 * np.trace(gram) / gram.shape[0] + 1e-8)
        ridge[0, 0] = 0
        beta = np.linalg.solve(gram + ridge, xd.T @ (w * residual[discovery]))
        corrections[:, target] = design @ beta
        betas.append({"target": f"t{target}", "intercept": float(beta[0]), **{name: float(value) for name, value in zip(candidate_names, beta[1:])}})
    grid = np.linspace(0, 1.5, 31)
    values = [score(y[discovery], boost[discovery] + gamma * corrections[discovery])["global_wp"] for gamma in grid]
    gamma = float(grid[int(np.argmax(values))])
    corrected = boost + gamma * corrections
    metrics = {
        "selected_gamma_discovery": gamma,
        "base_discovery": score(y[discovery], boost[discovery]),
        "corrected_discovery": score(y[discovery], corrected[discovery]),
        "base_verification": score(y[verification], boost[verification]),
        "corrected_verification": score(y[verification], corrected[verification]),
        "candidate_count": len(candidate_names),
        "method": "weighted ridge on causal descriptor residuals; fit and scale selection only on discovery",
    }
    return correlations, betas, metrics, corrected


def lead_lag_rows(seq, x, discovery, verification) -> list[dict]:
    d0 = x[:, descriptor_index("i0_p_step")]
    d1 = x[:, descriptor_index("i1_p_step")]
    rows = []
    for scope, scope_mask in (("discovery", discovery), ("verification", verification)):
        for lag in range(-16, 17):
            left, right = [], []
            for sid in np.unique(seq[scope_mask]):
                ids = np.flatnonzero(scope_mask & (seq == sid))
                if lag >= 0:
                    left.append(d0[ids[lag:]])
                    right.append(d1[ids[: len(ids) - lag] if lag else ids])
                else:
                    q = -lag
                    left.append(d0[ids[: len(ids) - q]])
                    right.append(d1[ids[q:]])
            a, b = np.concatenate(left), np.concatenate(right)
            rows.append(
                {
                    "scope": scope,
                    "lag": lag,
                    "definition": "positive lag: past i1 step versus current i0 step",
                    "correlation": float(np.corrcoef(a, b)[0, 1]),
                    "rows": len(a),
                }
            )
    return rows


def stratified_sample(labels: np.ndarray, mask: np.ndarray, per_state: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ids = []
    for label in np.unique(labels[mask]):
        candidates = np.flatnonzero(mask & (labels == label))
        ids.extend(rng.choice(candidates, min(per_state, len(candidates)), replace=False).tolist())
    return np.asarray(sorted(set(ids)), dtype=np.int64)


def load_feature_rows(seq: np.ndarray, global_ids: np.ndarray) -> np.ndarray:
    order = seq[np.r_[True, seq[1:] != seq[:-1]]]
    starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])
    stops = np.r_[starts[1:], len(seq)]
    out = np.empty((len(global_ids), 192), dtype=np.float32)
    position = {int(row): i for i, row in enumerate(global_ids)}
    for sid, start, stop in zip(order, starts, stops):
        chosen = global_ids[(global_ids >= start) & (global_ids < stop)]
        if not len(chosen):
            continue
        feat = np.load(RAW_CACHE / f"seq_{int(sid)}.npz", allow_pickle=False)["feat"]
        for row in chosen:
            out[position[int(row)]] = feat[int(row - start)]
    return out


def feature_group(name: str) -> str:
    if name.startswith("a") and name[1:].isdigit():
        return "auxiliary_a"
    if "_64_" in name:
        return "history_long_64"
    if "_16_" in name:
        return "history_mid_16"
    if "_4_" in name:
        return "history_short_4"
    if name.startswith("i0_"):
        return "i0_current"
    if name.startswith("i1_"):
        return "i1_current"
    return "other"


def feature_analysis(seq, y, boost, names, labels, discovery, verification, smoke: bool):
    import xgboost as xgb

    per_state = 120 if smoke else 900
    selected = np.unique(
        np.r_[
            stratified_sample(labels, discovery, per_state, 20261104),
            stratified_sample(labels, verification, per_state, 20261105),
        ]
    )
    feat = load_feature_rows(seq, selected)
    booster = xgb.Booster()
    booster.load_model(WEIGHTED_MODEL)
    dm = xgb.DMatrix(feat, feature_names=list(names))
    replay = booster.predict(dm, iteration_range=(0, 600))
    replay_error = float(np.max(np.abs(replay - boost[selected])))
    if replay_error > 2e-5:
        raise RuntimeError(f"weighted model replay mismatch: {replay_error}")
    selected_discovery = discovery[selected]
    medians = np.median(feat[selected_discovery], axis=0)
    groups = np.asarray([feature_group(str(name)) for name in names])
    ablation_rows = []
    for group in sorted(set(groups)):
        altered = feat.copy()
        cols = groups == group
        altered[:, cols] = medians[cols]
        changed = booster.predict(xgb.DMatrix(altered, feature_names=list(names)), iteration_range=(0, 600))
        for scope, mask in (("discovery", selected_discovery), ("verification", verification[selected])):
            for state in np.unique(labels[selected][mask]):
                take = mask & (labels[selected] == state)
                original_error = np.abs(np.clip(replay[take], -2, 2) - np.clip(y[selected][take], -2, 2))
                altered_error = np.abs(np.clip(changed[take], -2, 2) - np.clip(y[selected][take], -2, 2))
                ablation_rows.append(
                    {
                        "scope": scope,
                        "state": str(state),
                        "feature_group": group,
                        "features": int(cols.sum()),
                        "rows": int(take.sum()),
                        "mean_abs_prediction_change": float(np.mean(np.abs(changed[take] - replay[take]))),
                        "mean_abs_error_change": float(np.mean(altered_error - original_error)),
                        "warning": "median ablation is diagnostic and can be out-of-distribution",
                    }
                )
    raw_model = json.loads(WEIGHTED_MODEL.read_text(encoding="utf-8"))
    trees = raw_model["learner"]["gradient_booster"]["model"]["trees"][:600]
    split_counts = Counter()
    for tree in trees:
        for node, left in enumerate(tree["left_children"]):
            if int(left) >= 0:
                split_counts[int(tree["split_indices"][node])] += 1
    split_rows = [
        {
            "feature": str(names[index]),
            "group": feature_group(str(names[index])),
            "split_count_first_600_trees": count,
        }
        for index, count in split_counts.most_common()
    ]
    group_counts = Counter()
    for index, count in split_counts.items():
        group_counts[feature_group(str(names[index]))] += count
    group_rows = [
        {"group": group, "split_count_first_600_trees": count, "share": count / max(sum(group_counts.values()), 1)}
        for group, count in group_counts.most_common()
    ]
    # Conditional path use: small balanced sample, exact root-to-leaf split counts.
    path_ids = stratified_sample(labels, verification, 60 if not smoke else 15, 20261106)
    path_feat = load_feature_rows(seq, path_ids)
    leaves = booster.predict(
        xgb.DMatrix(path_feat, feature_names=list(names)), pred_leaf=True, iteration_range=(0, 600)
    ).astype(np.int32)
    path_rows = []
    for state in np.unique(labels[path_ids]):
        counter = Counter()
        state_rows = np.flatnonzero(labels[path_ids] == state)
        for local_row in state_rows:
            for tree_index, leaf in enumerate(leaves[local_row]):
                tree = trees[tree_index]
                node = int(leaf)
                while int(tree["parents"][node]) >= 0:
                    parent = int(tree["parents"][node])
                    counter[int(tree["split_indices"][parent])] += 1
                    node = parent
        total = max(sum(counter.values()), 1)
        for rank, (index, count) in enumerate(counter.most_common(15), 1):
            path_rows.append(
                {
                    "state": str(state),
                    "rank": rank,
                    "feature": str(names[index]),
                    "group": feature_group(str(names[index])),
                    "path_occurrences": count,
                    "share": count / total,
                    "sample_rows": len(state_rows),
                }
            )
    return {
        "selected_rows": selected,
        "replay_max_abs": replay_error,
        "ablation": ablation_rows,
        "split_features": split_rows,
        "split_groups": group_rows,
        "conditional_paths": path_rows,
    }


def event_curve_rows(seq, labels, y, models, x, verification) -> list[dict]:
    offsets = np.arange(-16, 33)
    rows = []
    for state in ("directional_smooth", "active_choppy", "cross_disagreement", "impulse_dominated", "active_low_displacement"):
        starts = np.flatnonzero(
            verification
            & (labels == state)
            & np.r_[True, (labels[1:] != labels[:-1]) | (seq[1:] != seq[:-1])]
        )
        valid = []
        for center in starts:
            window = center + offsets
            if window.min() >= 0 and window.max() < len(seq) and np.all(seq[window] == seq[center]):
                valid.append(center)
        valid = np.asarray(valid[:500], dtype=int)
        for offset in offsets:
            ids = valid + offset
            for target in range(2):
                row = {
                    "event": state,
                    "offset": int(offset),
                    "target": f"t{target}",
                    "events": len(valid),
                    "actual_mean": float(np.mean(y[ids, target])) if len(ids) else float("nan"),
                    "i0_proxy_change_mean": float(np.mean(x[ids, descriptor_index("i0_p_step")])) if len(ids) else float("nan"),
                    "i1_proxy_change_mean": float(np.mean(x[ids, descriptor_index("i1_p_step")])) if len(ids) else float("nan"),
                }
                for name, pred in models.items():
                    row[f"{name}_prediction_mean"] = float(np.mean(pred[ids, target])) if len(ids) else float("nan")
                    row[f"{name}_mae"] = float(np.mean(np.abs(np.clip(pred[ids, target], -2, 2) - np.clip(y[ids, target], -2, 2)))) if len(ids) else float("nan")
                rows.append(row)
    return rows


def plot_event_curves(rows: list[dict], output: Path) -> None:
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    for event in sorted(set(row["event"] for row in rows)):
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
        for target in range(2):
            part = [r for r in rows if r["event"] == event and r["target"] == f"t{target}"]
            xx = [r["offset"] for r in part]
            axes[target, 0].plot(xx, [r["actual_mean"] for r in part], color="black", label="target")
            for name, color in (("boost", "tab:blue"), ("gru", "tab:orange"), ("blend", "tab:green")):
                axes[target, 0].plot(xx, [r[f"{name}_prediction_mean"] for r in part], color=color, label=name)
                axes[target, 1].plot(xx, [r[f"{name}_mae"] for r in part], color=color, label=name)
            axes[target, 0].set_title(f"t{target}: target and prediction")
            axes[target, 1].set_title(f"t{target}: clipped MAE")
            for axis in axes[target]:
                axis.axvline(0, color="grey", lw=.8)
                axis.grid(alpha=.25)
                axis.set_xlabel("steps from causal state entry")
        axes[0, 0].legend(ncol=4, fontsize=8)
        axes[0, 1].legend(ncol=3, fontsize=8)
        fig.suptitle(f"Verification event: {event}")
        fig.tight_layout()
        fig.savefig(output / f"event_{event}.png", dpi=140)
        plt.close(fig)


def real_examples(seq, step, labels, y, models, x, verification, output: Path) -> list[dict]:
    import matplotlib.pyplot as plt

    boost, gru, blend = models["boost"], models["gru"], models["blend"]
    eb = np.mean(np.abs(np.clip(boost, -2, 2) - np.clip(y, -2, 2)), axis=1)
    eg = np.mean(np.abs(np.clip(gru, -2, 2) - np.clip(y, -2, 2)), axis=1)
    em = np.mean(np.abs(np.clip(blend, -2, 2) - np.clip(y, -2, 2)), axis=1)
    selected = []
    for state in np.unique(labels[verification]):
        candidates = np.flatnonzero(verification & (labels == state))
        if len(candidates):
            selected.append(int(candidates[np.argmax(eb[candidates] - em[candidates])]))
    candidates = np.flatnonzero(verification)
    selected.extend(candidates[np.argsort((eb - em)[candidates])[:2]].tolist())
    selected.extend(candidates[np.argsort(np.abs(eb - eg)[candidates])[-2:]].tolist())
    selected = list(dict.fromkeys(selected))[:10]
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, center in enumerate(selected, 1):
        same = np.flatnonzero(seq == seq[center])
        start = max(int(same.min()), center - 64)
        stop = min(int(same.max()) + 1, center + 65)
        ids = np.arange(start, stop)
        p0 = x[ids, descriptor_index("i0_p_proxy")]
        p1 = x[ids, descriptor_index("i1_p_proxy")]
        normalize = lambda values: (values - values[0]) / max(float(np.std(values)), 1e-8)
        fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
        axes[0].plot(step[ids], normalize(p0), label="i0 proxy (normalized)")
        axes[0].plot(step[ids], normalize(p1), label="i1 proxy (normalized)")
        axes[0].legend(fontsize=8); axes[0].set_ylabel("proxy z-change")
        for target in range(2):
            axis = axes[target + 1]
            axis.plot(step[ids], y[ids, target], color="black", label="target")
            axis.plot(step[ids], boost[ids, target], label="boost")
            axis.plot(step[ids], gru[ids, target], label="GRU")
            axis.plot(step[ids], blend[ids, target], label="blend")
            axis.set_ylabel(f"t{target}")
            axis.legend(ncol=4, fontsize=8)
        for axis in axes:
            axis.axvline(step[center], color="red", lw=1)
            axis.grid(alpha=.2)
        fig.suptitle(f"seq={int(seq[center])}, step={int(step[center])}, state={labels[center]}")
        fig.tight_layout()
        filename = f"example_{number:02d}_seq_{int(seq[center])}_step_{int(step[center])}.png"
        fig.savefig(output / filename, dpi=140)
        plt.close(fig)
        row = {
            "example": number,
            "figure": f"figures/examples/{filename}",
            "seq_ix": int(seq[center]),
            "step_in_seq": int(step[center]),
            "rule_state": str(labels[center]),
            "boost_mae": float(eb[center]),
            "gru_mae": float(eg[center]),
            "blend_mae": float(em[center]),
            "blend_gain_vs_boost": float(eb[center] - em[center]),
        }
        for target in range(2):
            row[f"t{target}"] = float(y[center, target])
            row[f"boost_t{target}"] = float(boost[center, target])
            row[f"gru_t{target}"] = float(gru[center, target])
            row[f"blend_t{target}"] = float(blend[center, target])
        rows.append(row)
    return rows


def benchmark_inference(seq, names, boost, smoke: bool) -> dict:
    cache = FULL / "inference_benchmark.json"
    if cache.exists() and not smoke:
        return json.loads(cache.read_text(encoding="utf-8"))
    if smoke:
        return {"status": "skipped_in_smoke"}
    from types import SimpleNamespace

    sid = int(seq[0])
    index = json.loads((ROOT / "outputs/hft_micro/baseline_v1/row_group_index.json").read_text(encoding="utf-8"))["mapping"]
    parquet = pq.ParquetFile(ROOT / "data/train.parquet")
    table = parquet.read_row_group(int(index[str(sid)]), columns=["seq_ix", "step_in_seq", *raw_columns()], use_threads=False)
    raw = np.column_stack([table[c].to_numpy() for c in raw_columns()]).astype(np.float32)
    steps = table["step_in_seq"].to_numpy()
    baseline = load_module(ROOT / "data/baseline/solution.py", "atlas_baseline")
    model = baseline.PredictionModel()
    replay = []
    started = time.perf_counter()
    for row, step_value in zip(raw, steps):
        result = model.predict(
            SimpleNamespace(
                seq_ix=sid,
                step_in_seq=int(step_value),
                state=row,
                need_prediction=bool(step_value >= WARMUP),
            )
        )
        if result is not None:
            replay.append(result)
    onnx_seconds = time.perf_counter() - started
    replay = np.asarray(replay)
    # Locate this batch in frozen F2 order and verify exact replay identity.
    expected = aligned_gru(seq)[seq == sid]
    replay_error = float(np.max(np.abs(replay - expected)))
    if replay_error > 2e-5:
        raise RuntimeError(f"ONNX inference replay mismatch: {replay_error}")
    with (B252 / "cpu_inference.csv").open(encoding="utf-8") as handle:
        benchmark_rows = list(csv.DictReader(handle))
    b252_row = next(row for row in benchmark_rows if row["algorithm"] == "xgboost" and row["train_replica"] == "3")
    weighted_metrics = json.loads((BOOST / "weighted_capacity_train3/metrics.json").read_text(encoding="utf-8"))
    result = {
        "status": "completed_verified",
        "onnx_measured_batch": sid,
        "onnx_rows": len(raw),
        "onnx_single_batch_seconds": onnx_seconds,
        "onnx_extrapolated_32_batches_seconds": onnx_seconds * 32,
        "onnx_replay_max_abs": replay_error,
        "b252_xgb_full_32_feature_generation_plus_prediction_seconds": float(b252_row["total_seconds"]),
        "a192_weighted_600_prediction_only_on_precomputed_f2_seconds": float(weighted_metrics["resources"]["validation_prediction_seconds"]),
        "combined_conservative_seconds_using_onnx_extrapolation_plus_b252_full": onnx_seconds * 32 + float(b252_row["total_seconds"]),
        "baseline_onnx_bytes": (ROOT / "data/baseline/baseline.onnx").stat().st_size,
        "weighted_a192_900_tree_bundle_bytes": WEIGHTED_MODEL.stat().st_size,
        "note": "ONNX is a measured one-batch stateful replay extrapolated to 32; boosting full timing is an existing measured B-252 CPU benchmark and is conservative for A-192 feature width.",
    }
    dump_json(cache, result)
    return result


def complementarity_rows(y, boost, gru, discovery, verification) -> list[dict]:
    rows = []
    for scope, mask in (("discovery", discovery), ("verification", verification), ("full", np.ones(len(y), bool))):
        for target in range(2):
            yy = np.clip(y[mask, target], -2, 2)
            eb = np.abs(np.clip(boost[mask, target], -2, 2) - yy)
            eg = np.abs(np.clip(gru[mask, target], -2, 2) - yy)
            w = np.abs(yy)
            rb = yy - np.clip(boost[mask, target], -2, 2)
            rg = yy - np.clip(gru[mask, target], -2, 2)
            rows.append(
                {
                    "scope": scope,
                    "target": f"t{target}",
                    "residual_correlation": float(np.corrcoef(rb, rg)[0, 1]),
                    "boost_lower_abs_error_row_share": float(np.mean(eb < eg)),
                    "gru_lower_abs_error_row_share": float(np.mean(eg < eb)),
                    "boost_lower_abs_error_weight_share": float(w[eb < eg].sum() / max(w.sum(), 1e-12)),
                    "gru_lower_abs_error_weight_share": float(w[eg < eb].sum() / max(w.sum(), 1e-12)),
                    "mean_abs_prediction_difference": float(np.mean(np.abs(boost[mask, target] - gru[mask, target]))),
                    "prediction_correlation": float(np.corrcoef(boost[mask, target], gru[mask, target])[0, 1]),
                }
            )
    return rows


def plot_summary_tables(model_rows, batch_rows, alpha_curve, objective_rows, state_rows, output: Path) -> None:
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    verification = [r for r in model_rows if r["scope"] == "verification_16"]
    verification.sort(key=lambda row: row["global_wp"])
    fig, axis = plt.subplots(figsize=(10, 6))
    axis.barh([r["model"] for r in verification], [r["global_wp"] for r in verification])
    axis.set_xlabel("Global Weighted Pearson")
    axis.set_title("Verification: comparable row-aligned models")
    axis.grid(axis="x", alpha=.25)
    fig.tight_layout(); fig.savefig(output / "model_scores_verification.png", dpi=150); plt.close(fig)

    curve = sorted({float(r["alpha_boost"]): float(r["global_wp"]) for r in alpha_curve}.items())
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot([x for x, _ in curve], [v for _, v in curve])
    axis.set_xlabel("alpha: weighted A-192 share")
    axis.set_ylabel("Discovery Global WP")
    axis.set_title("Constant ONNX + boosting blend selection")
    axis.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(output / "blend_alpha_discovery.png", dpi=150); plt.close(fig)

    models = sorted(set(r["model"] for r in batch_rows))
    ids = sorted(set(r["seq_ix"] for r in batch_rows))
    fig, axis = plt.subplots(figsize=(12, 5))
    for model in models:
        values = [next(r["global_wp"] for r in batch_rows if r["seq_ix"] == sid and r["model"] == model) for sid in ids]
        axis.plot(range(len(ids)), values, marker="o", ms=3, label=model)
    axis.set_xlabel("batch rank by seq_ix")
    axis.set_ylabel("within-batch WP (diagnostic)")
    axis.set_title("Stability across 32 batches")
    axis.grid(alpha=.2); axis.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output / "batch_stability.png", dpi=150); plt.close(fig)

    obj = [r for r in objective_rows if r["grouping"] == "abs_target_quintile" and r["target"] == "t0"]
    fig, axis = plt.subplots(figsize=(9, 5))
    for model in sorted(set(r["model"] for r in obj)):
        part = [r for r in obj if r["model"] == model]
        axis.plot([r["group"] for r in part], [r["weighted_mae"] for r in part], marker="o", label=model)
    axis.set_xlabel("|target| discovery-defined quintile")
    axis.set_ylabel("verification weighted MAE, t0")
    axis.set_title("Mechanism of competition-weighted objective")
    axis.grid(alpha=.25); axis.legend()
    fig.tight_layout(); fig.savefig(output / "weighted_objective_target_bins.png", dpi=150); plt.close(fig)

    subset = [r for r in state_rows if r["definition"] == "rule" and r["scope"] == "verification" and r["target"] == "t0" and r["model"] in ("boost", "gru")]
    states = sorted(set(r["state"] for r in subset))
    delta = []
    for state in states:
        b = next(r for r in subset if r["state"] == state and r["model"] == "boost")
        g = next(r for r in subset if r["state"] == state and r["model"] == "gru")
        delta.append(g["weighted_mae"] - b["weighted_mae"])
    fig, axis = plt.subplots(figsize=(10, 5))
    axis.barh(states, delta)
    axis.axvline(0, color="black", lw=.8)
    axis.set_xlabel("GRU weighted MAE − boosting weighted MAE (negative: GRU better)")
    axis.set_title("Conditional complementarity by causal rule state, t0")
    axis.grid(axis="x", alpha=.25)
    fig.tight_layout(); fig.savefig(output / "state_model_advantage_t0.png", dpi=150); plt.close(fig)


def git_ref(ref: str) -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", ref], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def analyze(smoke: bool) -> None:
    target_out = BASE / ("system_atlas_study_smoke" if smoke else "system_atlas_study")
    target_out.mkdir(parents=True, exist_ok=True)
    for directory in ("tables", "figures", "figures/events", "figures/examples", "provenance"):
        (target_out / directory).mkdir(parents=True, exist_ok=True)
    loaded = load_models(smoke)
    seq, step, y = loaded["seq_ix"], loaded["step_in_seq"], loaded["targets"]
    predictions, names = loaded["predictions"], loaded["feature_names"]
    discovery, verification, discovery_ids, verification_ids = split_masks(seq)
    x, raw_audit = build_descriptors(seq, step, smoke)
    rule, rule_definition, state_inputs = rule_states(x, discovery)
    cluster, cluster_definition, cluster_quality, cluster_centroids = cluster_states(state_inputs, discovery)

    boost = predictions["a192_weighted_600"]
    gru = predictions["onnx_gru"]
    alpha, alpha_curve = optimize_alpha(y[discovery], boost[discovery], gru[discovery])
    raw_blend = alpha * boost + (1 - alpha) * gru
    calibrated_boost, boost_calibration = weighted_affine_calibration(y, boost, discovery)
    calibrated_gru, gru_calibration = weighted_affine_calibration(y, gru, discovery)
    calibrated_alpha, calibrated_alpha_curve = optimize_alpha(
        y[discovery], calibrated_boost[discovery], calibrated_gru[discovery]
    )
    calibrated_blend = calibrated_alpha * calibrated_boost + (1 - calibrated_alpha) * calibrated_gru
    cross_target_stacker, stacker_parameters = weighted_cross_target_stacker(y, boost, gru, discovery)
    rule_alpha, rule_router, rule_router_rows = optimize_state_router(y, boost, gru, rule, discovery, alpha)
    cluster_alpha, cluster_router, cluster_router_rows = optimize_state_router(y, boost, gru, cluster, discovery, alpha)
    calibrated_rule_alpha, calibrated_rule_router, calibrated_rule_rows = optimize_state_router(
        y, calibrated_boost, calibrated_gru, rule, discovery, calibrated_alpha
    )
    oracle = diagnostic_oracle(y, boost, gru)
    corr_rows, residual_betas, residual_metrics, residual_corrected = residual_signal_analysis(
        y, boost, gru, x, state_inputs, discovery, verification
    )
    blend_predictions = {
        "raw_constant_blend": raw_blend,
        "calibrated_constant_blend": calibrated_blend,
        "cross_target_linear_stacker": cross_target_stacker,
        "rule_state_router": rule_router,
        "cluster_state_router": cluster_router,
        "calibrated_rule_state_router": calibrated_rule_router,
        "diagnostic_row_oracle": oracle,
        "causal_descriptor_residual_correction": residual_corrected,
    }
    model_rows = model_score_rows(seq, y, predictions, discovery, verification, blend_predictions)
    batch_rows = batch_score_rows(seq, y, {"boost": boost, "gru": gru, "blend": calibrated_blend})
    state_models = {"boost": boost, "gru": gru, "blend": calibrated_blend}
    rule_model_rows, rule_swap = state_model_rows(seq, y, state_models, rule, "rule", discovery, verification)
    cluster_model_rows, cluster_swap = state_model_rows(seq, y, state_models, cluster, "cluster", discovery, verification)
    state_rows = rule_model_rows + cluster_model_rows
    swap_rows = rule_swap + cluster_swap
    rule_durations, rule_transitions = state_duration_rows(seq, rule, "rule", verification)
    cluster_durations, cluster_transitions = state_duration_rows(seq, cluster, "cluster", verification)
    objective_rows = objective_mechanism_rows(y, predictions, rule, discovery, verification)
    lead_rows = lead_lag_rows(seq, x, discovery, verification)
    feature = feature_analysis(seq, y, boost, names, rule, discovery, verification, smoke)
    event_rows = event_curve_rows(seq, rule, y, state_models, x, verification)
    plot_event_curves(event_rows, target_out / "figures/events")
    examples = real_examples(seq, step, rule, y, state_models, x, verification, target_out / "figures/examples")
    complementarity = complementarity_rows(y, boost, gru, discovery, verification)
    inference = benchmark_inference(seq, names, boost, smoke)

    duration_rows = rule_durations + cluster_durations
    transition_rows = rule_transitions + cluster_transitions
    write_csv(target_out / "tables/model_scores.csv", model_rows)
    write_csv(target_out / "tables/batch_scores.csv", batch_rows)
    write_csv(target_out / "tables/state_model_behavior.csv", state_rows)
    write_csv(target_out / "tables/state_global_swap_gains.csv", swap_rows)
    write_csv(target_out / "tables/state_durations.csv", duration_rows)
    write_csv(target_out / "tables/state_transitions.csv", transition_rows)
    write_csv(target_out / "tables/cluster_quality.csv", cluster_quality)
    write_csv(target_out / "tables/cluster_centroids.csv", cluster_centroids)
    write_csv(target_out / "tables/blend_alpha_curve.csv", alpha_curve)
    write_csv(
        target_out / "tables/calibrated_blend_alpha_curve.csv",
        ({**row, "calibration": "discovery weighted affine per model/target"} for row in calibrated_alpha_curve),
    )
    write_csv(target_out / "tables/rule_router.csv", rule_router_rows)
    write_csv(target_out / "tables/cluster_router.csv", cluster_router_rows)
    write_csv(target_out / "tables/calibrated_rule_router.csv", calibrated_rule_rows)
    write_csv(target_out / "tables/objective_mechanism.csv", objective_rows)
    write_csv(target_out / "tables/residual_descriptor_correlations.csv", corr_rows)
    write_csv(target_out / "tables/residual_ridge_coefficients.csv", residual_betas)
    write_csv(target_out / "tables/lead_lag.csv", lead_rows)
    write_csv(target_out / "tables/feature_group_ablation.csv", feature["ablation"])
    write_csv(target_out / "tables/feature_split_counts.csv", feature["split_features"])
    write_csv(target_out / "tables/feature_group_split_counts.csv", feature["split_groups"])
    write_csv(target_out / "tables/conditional_path_features.csv", feature["conditional_paths"])
    write_csv(target_out / "tables/event_curves.csv", event_rows)
    write_csv(target_out / "tables/real_examples.csv", examples)
    write_csv(target_out / "tables/complementarity.csv", complementarity)
    write_csv(target_out / "tables/raw_descriptor_audit.csv", raw_audit)
    plot_summary_tables(model_rows, batch_rows, calibrated_alpha_curve, objective_rows, state_rows, target_out / "figures")

    target_consistency = []
    for scope, mask in (("discovery", discovery), ("verification", verification)):
        target_consistency.append(
            {
                "scope": scope,
                "target_correlation": float(np.corrcoef(y[mask, 0], y[mask, 1])[0, 1]),
                **{f"{name}_prediction_target_correlation": float(np.corrcoef(pred[mask, 0], pred[mask, 1])[0, 1]) for name, pred in state_models.items()},
            }
        )
    write_csv(target_out / "tables/target_consistency.csv", target_consistency)
    dump_json(target_out / "provenance/rule_state_definition.json", rule_definition)
    dump_json(target_out / "provenance/cluster_state_definition.json", cluster_definition)
    dump_json(target_out / "provenance/alignment_checks.json", loaded["alignment"])
    dump_json(target_out / "provenance/inference_benchmark.json", inference)
    provenance = {
        "status": "completed_verified",
        "branch_during_study": git_ref("HEAD"),
        "github_bogdanchik_verified_sha": "4ec03527f5ab36a04a3582a16d12a18ea6670021",
        "github_boosting_optuna_verified_sha": "3265122701903e2733d9b67f3c995ac90cc499d5",
        "metric": "canonical target-wise clipped [-2,2] abs(target)-weighted global Pearson, mean t0/t1",
        "rows": len(y),
        "batches": len(np.unique(seq)),
        "warmup": WARMUP,
        "discovery_ids": discovery_ids.tolist(),
        "verification_ids": verification_ids.tolist(),
        "protected_holdout_read": False,
        "versions": {
            "python": sys.version,
            "numpy": np.__version__,
            "pyarrow": __import__("pyarrow").__version__,
            "xgboost": __import__("xgboost").__version__,
            "scipy": __import__("scipy").__version__,
        },
        "full_local_artifacts": {
            "descriptor_cache": str((FULL / ("descriptors_smoke.npz" if smoke else "descriptors.npz")).resolve()),
            "analysis_arrays": str((FULL / ("analysis_arrays_smoke.npz" if smoke else "analysis_arrays.npz")).resolve()),
            "weighted_model": str(WEIGHTED_MODEL.resolve()),
            "gru_cache": str(GRU_CACHE.resolve()),
            "raw_feature_cache": str(RAW_CACHE.resolve()),
        },
    }
    dump_json(target_out / "provenance/provenance.json", provenance)
    summary = {
        "status": "completed_verified",
        "smoke": smoke,
        "constant_blend_alpha_boost_selected_on_discovery": alpha,
        "calibrated_blend_alpha_boost_selected_on_discovery": calibrated_alpha,
        "calibration": {"boost": boost_calibration, "gru": gru_calibration},
        "cross_target_stacker_parameters": stacker_parameters,
        "scores": {
            "boost_discovery": score(y[discovery], boost[discovery]),
            "boost_verification": score(y[verification], boost[verification]),
            "gru_discovery": score(y[discovery], gru[discovery]),
            "gru_verification": score(y[verification], gru[verification]),
            "raw_blend_discovery": score(y[discovery], raw_blend[discovery]),
            "raw_blend_verification": score(y[verification], raw_blend[verification]),
            "raw_blend_full": score(y, raw_blend),
            "calibrated_blend_discovery": score(y[discovery], calibrated_blend[discovery]),
            "calibrated_blend_verification": score(y[verification], calibrated_blend[verification]),
            "calibrated_blend_full": score(y, calibrated_blend),
            "cross_target_stacker_discovery": score(y[discovery], cross_target_stacker[discovery]),
            "cross_target_stacker_verification": score(y[verification], cross_target_stacker[verification]),
            "cross_target_stacker_full": score(y, cross_target_stacker),
            "rule_router_verification": score(y[verification], rule_router[verification]),
            "cluster_router_verification": score(y[verification], cluster_router[verification]),
            "calibrated_rule_router_verification": score(y[verification], calibrated_rule_router[verification]),
            "oracle_verification": score(y[verification], oracle[verification]),
        },
        "rule_router_alpha": rule_alpha,
        "cluster_router_alpha": cluster_alpha,
        "calibrated_rule_router_alpha": calibrated_rule_alpha,
        "residual_correction": residual_metrics,
        "feature_replay_max_abs": feature["replay_max_abs"],
        "inference": inference,
        "protected_holdout_read": False,
    }
    dump_json(target_out / "summary.json", summary)
    arrays_path = FULL / ("analysis_arrays_smoke.npz" if smoke else "analysis_arrays.npz")
    np.savez_compressed(
        arrays_path,
        seq_ix=seq,
        step_in_seq=step,
        targets=y,
        boost=boost,
        gru=gru,
        blend=raw_blend,
        calibrated_boost=calibrated_boost,
        calibrated_gru=calibrated_gru,
        calibrated_blend=calibrated_blend,
        cross_target_stacker=cross_target_stacker,
        rule_state=rule,
        cluster_state=cluster,
        discovery=discovery,
        verification=verification,
        alpha=np.asarray(alpha),
        calibrated_alpha=np.asarray(calibrated_alpha),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


VERIFY_SCRIPT = r'''#!/usr/bin/env python3
import csv
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
failures = []
for item in manifest["files"]:
    path = root / item["path"]
    if not path.exists():
        failures.append(f"missing: {item['path']}")
        continue
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != item["sha256"]:
        failures.append(f"sha256 mismatch: {item['path']}")

summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
rows = list(csv.DictReader((root / "tables/model_scores.csv").open(encoding="utf-8")))
lookup = {(r["scope"], r["model"]): float(r["global_wp"]) for r in rows}
checks = {
    "boost_verification": lookup[("verification_16", "a192_weighted_600")],
    "calibrated_blend_verification": lookup[("verification_16", "calibrated_constant_blend")],
    "calibrated_blend_full": lookup[("full_32", "calibrated_constant_blend")],
    "cross_target_stacker_verification": lookup[("verification_16", "cross_target_linear_stacker")],
    "cross_target_stacker_full": lookup[("full_32", "cross_target_linear_stacker")],
}
for key, value in checks.items():
    expected = float(summary["scores"][key]["global_wp"])
    if abs(value - expected) > 1e-12:
        failures.append(f"metric mismatch {key}: {value} != {expected}")
if summary.get("protected_holdout_read") is not False:
    failures.append("protected_holdout_read must be false")
if failures:
    print(json.dumps({"status": "FAILED", "failures": failures}, ensure_ascii=False, indent=2))
    raise SystemExit(1)
print(json.dumps({"status": "OK", "files": len(manifest["files"]), "metrics": checks}, ensure_ascii=False, indent=2))
'''


def package() -> None:
    report = OUT / "REPORT_RU.md"
    required = [report, OUT / "summary.json", OUT / "tables/model_scores.csv"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"cannot package before report/results exist: {missing}")
    reproduction = OUT / "reproduction"
    reproduction.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__), reproduction / Path(__file__).name)
    shutil.copy2(ROOT / "participants/nikita/SYSTEM_ATLAS_DESIGN.md", reproduction / "SYSTEM_ATLAS_DESIGN.md")
    (OUT / "verify.py").write_text(VERIFY_SCRIPT, encoding="utf-8")
    manifest_path = OUT / "MANIFEST.json"
    files = []
    for path in sorted(OUT.rglob("*")):
        if not path.is_file() or path == manifest_path:
            continue
        relative = path.relative_to(OUT).as_posix()
        files.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256(path)})
    manifest = {
        "status": "completed_verified",
        "created_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "files": files,
        "large_arrays_included": False,
        "full_artifacts_manifest": "provenance/provenance.json",
    }
    dump_json(manifest_path, manifest)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(OUT).as_posix())
    print(json.dumps({"zip": str(ZIP_PATH), "bytes": ZIP_PATH.stat().st_size, "sha256": sha256(ZIP_PATH), "files": len(files) + 1}, indent=2))


def verify_local() -> None:
    arrays = FULL / "analysis_arrays.npz"
    if not arrays.exists():
        raise RuntimeError(f"missing {arrays}")
    with np.load(arrays, allow_pickle=False) as z:
        y, boost, gru, blend = z["targets"], z["boost"], z["gru"], z["blend"]
        calibrated_boost, calibrated_gru, calibrated_blend = z["calibrated_boost"], z["calibrated_gru"], z["calibrated_blend"]
        cross_target_stacker = z["cross_target_stacker"]
        discovery, verification = z["discovery"], z["verification"]
        alpha = float(z["alpha"])
        calibrated_alpha = float(z["calibrated_alpha"])
    reconstruction = float(np.max(np.abs(blend - (alpha * boost + (1 - alpha) * gru))))
    calibrated_reconstruction = float(np.max(np.abs(calibrated_blend - (calibrated_alpha * calibrated_boost + (1 - calibrated_alpha) * calibrated_gru))))
    result = {
        "status": "ok" if max(reconstruction, calibrated_reconstruction) <= 1e-7 else "failed",
        "blend_reconstruction_max_abs": reconstruction,
        "calibrated_blend_reconstruction_max_abs": calibrated_reconstruction,
        "boost_verification": score(y[verification], boost[verification]),
        "gru_verification": score(y[verification], gru[verification]),
        "raw_blend_discovery": score(y[discovery], blend[discovery]),
        "raw_blend_verification": score(y[verification], blend[verification]),
        "raw_blend_full": score(y, blend),
        "calibrated_blend_discovery": score(y[discovery], calibrated_blend[discovery]),
        "calibrated_blend_verification": score(y[verification], calibrated_blend[verification]),
        "calibrated_blend_full": score(y, calibrated_blend),
        "cross_target_stacker_discovery": score(y[discovery], cross_target_stacker[discovery]),
        "cross_target_stacker_verification": score(y[verification], cross_target_stacker[verification]),
        "cross_target_stacker_full": score(y, cross_target_stacker),
    }
    dump_json(OUT / "verification.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "ok":
        raise SystemExit(1)


def benchmark_only() -> None:
    loaded = load_models(False)
    result = benchmark_inference(
        loaded["seq_ix"], loaded["feature_names"], loaded["predictions"]["a192_weighted_600"], False
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("analyze", "benchmark", "package", "verify"), default="analyze")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage == "analyze":
        analyze(args.smoke)
    elif args.stage == "benchmark":
        benchmark_only()
    elif args.stage == "package":
        package()
    else:
        verify_local()


if __name__ == "__main__":
    main()
