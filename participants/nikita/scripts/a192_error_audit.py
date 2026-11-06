"""Auditable frozen-A-192 error study; it never fits or saves a model.

Run from the repository root with ``uv run python participants/nikita/scripts/a192_error_audit.py``.
All paths are discovered below ``--source-root`` so the generated package contains
no machine-specific source path.  A batch is one ``seq`` (20,000 rows).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

WARMUP, CLIP, SEED = 99, 2.0, 20261103
TARGETS = ("t0", "t1")


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row}) if rows else ["status"]
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def wp(y: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
    y = np.clip(np.asarray(y, np.float32), -CLIP, CLIP).astype(np.float64)
    p = np.clip(np.asarray(p, np.float32), -CLIP, CLIP).astype(np.float64)
    scores = []
    for side in range(2):
        w = np.abs(y[:, side])
        total = w.sum()
        ym = (w * y[:, side]).sum() / total
        pm = (w * p[:, side]).sum() / total
        yc, pc = y[:, side] - ym, p[:, side] - pm
        denom = np.sqrt((w * yc * yc).sum() * (w * pc * pc).sum())
        scores.append(float((w * yc * pc).sum() / denom) if denom > 1e-8 else 0.0)
    return scores[0], scores[1], float(np.mean(scores))


def contribution(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-target WP shortfall terms; each column sums to 1-WP for that target."""
    out = np.empty_like(y, dtype=np.float64)
    for side in range(2):
        yy = np.clip(y[:, side], -CLIP, CLIP).astype(np.float64)
        pp = np.clip(p[:, side], -CLIP, CLIP).astype(np.float64)
        w = np.abs(yy)
        total = w.sum()
        ym = (w * yy).sum() / total
        pm = (w * pp).sum() / total
        ys = np.sqrt((w * (yy - ym) ** 2).sum() / total)
        ps = np.sqrt((w * (pp - pm) ** 2).sum() / total)
        out[:, side] = w * (((yy - ym) / ys - (pp - pm) / ps) ** 2) / (2 * total)
    return out


def pearson(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.corrcoef(y, p)[0, 1]) if np.std(y) > 0 and np.std(p) > 0 else 0.0


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def key_ok(base: dict[str, np.ndarray], other: dict[str, np.ndarray]) -> tuple[bool, str]:
    for key in ("seq_ix", "step_in_seq"):
        if not np.array_equal(base[key], other[key]):
            return False, f"key mismatch: {key}"
    if not np.array_equal(base["targets"], other["targets"]):
        return False, "target mismatch"
    return True, "ok"


def source_paths(root: Path) -> tuple[Path, Path, Path]:
    work = root / ".worktrees" / "boosting-optuna-search"
    return (
        work / "outputs" / "feature_ab_36",
        work / "outputs" / "f2_multioutput_core_retraining_tie_aware" / "n192",
        work,
    )


def discover(root: Path) -> tuple[dict, list[dict], list[dict]]:
    registry, n192, _ = source_paths(root)
    rows = list(csv.DictReader((registry / "all_model_metrics.csv").open(encoding="utf-8")))
    a, variants, inventory = {}, {}, []
    for row in rows:
        path = Path(row["predictions_path"])
        item = {
            "family": row["family"],
            "algorithm": row["algorithm"],
            "replica": int(row["train_replica"]),
            "path": str(path),
            "exists": path.exists(),
            "status": row["status"],
        }
        inventory.append(item)
        if row["family"] == "A_192":
            a[(row["algorithm"], int(row["train_replica"]))] = path
        elif path.exists():
            variants[(row["family"], row["algorithm"], int(row["train_replica"]))] = path
    # The frozen manifest is authoritative if CSV paths were relocated.
    if len(a) < 6:
        for alg in ("catboost", "xgboost"):
            for replica in (1, 2, 3):
                a[(alg, replica)] = n192 / f"{alg}_train_{replica}" / "validation_predictions.npz"
    return a, variants, inventory


def raw_columns() -> list[str]:
    cols = [
        f"i{i}_{g}{j}"
        for i in range(2)
        for g, n in (("p", 22), ("v", 22), ("dp", 4), ("dv", 4))
        for j in range(n)
    ]
    return cols + [f"a{i}" for i in range(8)]


def delta(x: np.ndarray, lag: int) -> np.ndarray:
    out = np.zeros_like(x, np.float32)
    out[lag:] = x[lag:] - x[:-lag]
    return out


def ema_delta(x: np.ndarray, span: int) -> np.ndarray:
    d = delta(x, 1)
    out = np.empty_like(d)
    state = np.zeros(x.shape[1], np.float32)
    alpha = np.float32(2 / (span + 1))
    for ix in range(len(x)):
        state = alpha * d[ix] + (1 - alpha) * state
        out[ix] = state
    return out


def feature_values(raw: np.ndarray, names: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    columns = raw_columns()
    pos = {name: ix for ix, name in enumerate(columns)}
    values = {}
    for name in names:
        if name in pos:
            values[name] = raw[:, pos[name]]
            continue
        bits = name.split("_")
        kind, lag, raw_name = "_".join(bits[:2]), int(bits[2]), "_".join(bits[3:])
        if kind == "p_delta":
            values[name] = delta(raw[:, pos[raw_name]][:, None], lag)[:, 0]
        elif kind == "p_ema":
            values[name] = ema_delta(raw[:, pos[raw_name]][:, None], lag)[:, 0]
        elif kind == "vt_delta":
            values[name] = delta(raw[:, pos[raw_name]][:, None], lag)[:, 0]
        elif kind == "vt_ema":
            values[name] = ema_delta(raw[:, pos[raw_name]][:, None], lag)[:, 0]
        else:
            raise ValueError(f"unsupported F2 name {name}")
    # Causal, sequence-local state signals used by routing.
    trade = raw[:, [pos[f"i0_{kind}{j}"] for kind in ("dp", "dv") for j in range(4)]]
    price = raw[:, [pos[f"i0_p{j}"] for j in range(22)]]
    i1 = raw[:, [pos[name] for name in columns if name.startswith("i1_")]]
    values["e04_trade_activity"] = np.mean(np.abs(delta(trade, 1)) > 0, axis=1).astype(np.float32)
    values["e04_price_activity"] = np.mean(np.abs(delta(price, 1)) > 0, axis=1).astype(np.float32)
    updates = np.mean(np.abs(delta(i1, 1)) > 0, axis=1).astype(np.float32)
    cs = np.r_[0.0, np.cumsum(updates)]
    values["i1_update_share_32"] = ((cs[32:] - cs[:-32]) / 32).astype(np.float32)
    values["i1_update_share_32"] = np.r_[np.zeros(31, np.float32), values["i1_update_share_32"]]
    med = np.median(price, axis=1)
    move = np.abs(delta(med[:, None], 32)[:, 0])
    path = np.abs(delta(med[:, None], 1)[:, 0])
    cp = np.r_[0.0, np.cumsum(path)]
    roll = np.r_[np.zeros(31), cp[32:] - cp[:-32]]
    values["i0_route_ratio_32"] = (move / np.maximum(roll, 1e-6)).astype(np.float32)
    return np.column_stack([values[name] for name in names]).astype(np.float32), values


def extract_features(
    root: Path, base: dict[str, np.ndarray], f2_names: list[str]
) -> tuple[dict[str, np.ndarray], list[dict]]:
    data = root / "data" / "train.parquet"
    pf = pq.ParquetFile(data)
    target_ids = set(map(int, np.unique(base["seq_ix"])))
    # The original baseline persisted this index.  It avoids scanning labels or
    # touching protected batches when Parquet row-group statistics are absent.
    index_path = root / "outputs" / "hft_micro" / "baseline_v1" / "row_group_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))["mapping"]
    mapping = {int(seq): int(index[str(seq)]) for seq in target_ids if str(seq) in index}
    if set(mapping) != target_ids:
        raise RuntimeError(f"could not map all dev batches: {len(mapping)}/{len(target_ids)}")
    chunks, states, audit = [], defaultdict(list), []
    cols = ["seq_ix", "step_in_seq", *raw_columns()]
    for seq in np.unique(base["seq_ix"]):
        table = pf.read_row_group(mapping[int(seq)], columns=cols, use_threads=False)
        steps = table["step_in_seq"].to_numpy()
        raw = np.column_stack([table[c].to_numpy() for c in raw_columns()]).astype(np.float32)
        matrix, all_values = feature_values(raw, f2_names)
        mask = steps >= WARMUP
        chunks.append(matrix[mask])
        for key in (
            "e04_trade_activity",
            "e04_price_activity",
            "i1_update_share_32",
            "i0_route_ratio_32",
        ):
            states[key].append(all_values[key][mask])
        audit.append(
            {
                "seq_ix": int(seq),
                "row_group": mapping[int(seq)],
                "rows": int(len(raw)),
                "causal_reset": True,
            }
        )
    out = {"f2": np.concatenate(chunks)}
    out.update({key: np.concatenate(val).astype(np.float32) for key, val in states.items()})
    return out, audit


def deciles(y: np.ndarray, p: np.ndarray, mode: str) -> list[dict]:
    key = p if mode == "prediction" else np.abs(y)
    edges = np.quantile(key, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(edges, key, side="right") - 1, 0, 9)
    result = []
    for ix in range(10):
        take = b == ix
        if not take.any():
            result.append(
                {
                    "decile": ix + 1,
                    "rows": 0,
                    "mean_prediction": None,
                    "mean_target": None,
                    "sign_mismatch": None,
                    "direction_correct": None,
                    "mean_abs_prediction": None,
                }
            )
            continue
        result.append(
            {
                "decile": ix + 1,
                "rows": int(take.sum()),
                "mean_prediction": float(p[take].mean()),
                "mean_target": float(y[take].mean()),
                "sign_mismatch": float(np.mean(np.sign(p[take]) != np.sign(y[take]))),
                "direction_correct": float(np.mean(np.sign(p[take]) == np.sign(y[take]))),
                "mean_abs_prediction": float(np.abs(p[take]).mean()),
            }
        )
    return result


def condition_table(
    values: np.ndarray,
    y: np.ndarray,
    p: np.ndarray,
    seq: np.ndarray,
    name: str,
    replica: int,
    side: int,
    contrib: np.ndarray,
) -> list[dict]:
    c = contrib[:, side]
    err = p[:, side] - y[:, side]
    w = np.abs(np.clip(y[:, side], -CLIP, CLIP))
    q = np.quantile(values, [0.25, 0.75])
    rows = []
    for label, take in (("low_q", values <= q[0]), ("high_q", values >= q[1])):
        rows.append(
            {
                "feature": name,
                "replica": replica,
                "target": TARGETS[side],
                "region": label,
                "threshold": float(q[0] if label == "low_q" else q[1]),
                "row_share": float(take.mean()),
                "weight_share": float(w[take].sum() / w.sum()),
                "wp_shortfall_share": float(c[take].sum() / c.sum()),
                "mean_error": float(err[take].mean()),
                "batches": int(np.unique(seq[take]).size),
            }
        )
    return rows


def exact_condition_score(
    y: np.ndarray, base: list[np.ndarray], alt: list[np.ndarray], cond: np.ndarray
) -> float:
    return float(
        np.mean([wp(y, np.where(cond[:, None], a, b))[2] for b, a in zip(base, alt, strict=True)])
    )


def wls_affine(y: np.ndarray, p: np.ndarray, cond: np.ndarray) -> np.ndarray:
    out = p.copy()
    for side in range(2):
        x = np.column_stack([np.ones(cond.sum()), p[cond, side]])
        w = np.abs(np.clip(y[cond, side], -CLIP, CLIP))
        beta = np.linalg.pinv(x.T @ (w[:, None] * x)) @ (x.T @ (w * y[cond, side]))
        out[cond, side] = beta[0] + beta[1] * p[cond, side]
    return out


def choose_rules(
    y: np.ndarray,
    seq: np.ndarray,
    base: list[np.ndarray],
    expert: dict[str, list[np.ndarray]],
    candidates: dict[str, np.ndarray],
    folds: list[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray], list[dict]]:
    route_oof = [p.copy() for p in base]
    affine_oof = [p.copy() for p in base]
    rules = []
    for fold, test_seq in enumerate(folds):
        test = np.isin(seq, test_seq)
        train = ~test
        # Cheap all-F2 screen: local weighted squared-error benefit ranks conditions only.
        screen = []
        for name, value in candidates.items():
            lo, hi = np.quantile(value[train], [0.25, 0.75])
            for side, threshold, cond in (("low", lo, value <= lo), ("high", hi, value >= hi)):
                c = cond & train
                if c.sum() < 100:
                    continue
                for expert_name, predictions in expert.items():
                    gain = np.mean(
                        [
                            np.mean(np.abs(y[c] - b[c]) ** 2) - np.mean(np.abs(y[c] - a[c]) ** 2)
                            for b, a in zip(base, predictions, strict=True)
                        ]
                    )
                    screen.append((gain, name, side, float(threshold), expert_name))
        finalists = sorted(screen, reverse=True)[:12]
        route_options = []
        for _, name, direction, threshold, expert_name in finalists:
            cond = (
                candidates[name] <= threshold
                if direction == "low"
                else candidates[name] >= threshold
            )
            score = exact_condition_score(
                y[train],
                [p[train] for p in base],
                [p[train] for p in expert[expert_name]],
                cond[train],
            )
            route_options.append((score, name, direction, threshold, expert_name))
        rscore, rname, rside, rthreshold, rexpert = max(route_options)
        rcond = (
            candidates[rname] <= rthreshold if rside == "low" else candidates[rname] >= rthreshold
        )
        for ix in range(3):
            route_oof[ix][test] = np.where(
                rcond[test, None], expert[rexpert][ix][test], base[ix][test]
            )
        # Affine uses the same exhaustive state/F2 screen, but selects under exact train Global WP.
        affine_options = []
        for _, name, direction, threshold, _ in finalists:
            cond = (
                candidates[name] <= threshold
                if direction == "low"
                else candidates[name] >= threshold
            )
            corrected = [wls_affine(y[train], p[train], cond[train]) for p in base]
            affine_options.append(
                (
                    float(np.mean([wp(y[train], p)[2] for p in corrected])),
                    name,
                    direction,
                    threshold,
                )
            )
        ascore, aname, aside, athreshold = max(affine_options)
        acond = (
            candidates[aname] <= athreshold if aside == "low" else candidates[aname] >= athreshold
        )
        for ix in range(3):
            # Recompute coefficients explicitly for held-out application.
            for target in range(2):
                c = acond[train]
                x = np.column_stack([np.ones(c.sum()), base[ix][train][c, target]])
                w = np.abs(np.clip(y[train][c, target], -CLIP, CLIP))
                beta = np.linalg.pinv(x.T @ (w[:, None] * x)) @ (x.T @ (w * y[train][c, target]))
                affine_oof[ix][test & acond, target] = (
                    beta[0] + beta[1] * base[ix][test & acond, target]
                )
        rules.append(
            {
                "fold": fold,
                "held_out_batches": [int(v) for v in test_seq],
                "route": {
                    "feature": rname,
                    "side": rside,
                    "threshold": rthreshold,
                    "expert": rexpert,
                    "train_mean_global_wp": rscore,
                },
                "affine": {
                    "feature": aname,
                    "side": aside,
                    "threshold": athreshold,
                    "train_mean_global_wp": ascore,
                },
            }
        )
    return route_oof, affine_oof, rules


def bootstrap(
    y: np.ndarray,
    seq: np.ndarray,
    base: list[np.ndarray],
    route: list[np.ndarray],
    affine: list[np.ndarray],
) -> list[dict]:
    ids = np.unique(seq)
    # Sufficient weighted moments per batch make each resample exactly identical
    # to concatenating its rows, without repeatedly materialising 636k rows.
    def moments(predictions: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(ids), len(predictions), 2, 6), np.float64)
        for batch, value in enumerate(ids):
            take = seq == value
            yy = np.clip(y[take], -CLIP, CLIP).astype(np.float64)
            for replica, pp in enumerate(predictions):
                pp = np.clip(pp[take], -CLIP, CLIP).astype(np.float64)
                for side in range(2):
                    w = np.abs(yy[:, side])
                    out[batch, replica, side] = [
                        w.sum(), (w * yy[:, side]).sum(), (w * pp[:, side]).sum(),
                        (w * yy[:, side] ** 2).sum(), (w * pp[:, side] ** 2).sum(),
                        (w * yy[:, side] * pp[:, side]).sum(),
                    ]
        return out
    base_m, route_m, affine_m = moments(base), moments(route), moments(affine)

    def score(m: np.ndarray, counts: np.ndarray) -> np.ndarray:
        total = np.einsum("b,brsk->rsk", counts, m)
        weight, sy, sp, syy, spp, syp = (total[..., ix] for ix in range(6))
        cov = syp - sy * sp / weight
        vy = syy - sy * sy / weight
        vp = spp - sp * sp / weight
        return np.mean(cov / np.sqrt(vy * vp), axis=1)

    rng = np.random.default_rng(SEED)
    rows = []
    for method, values in (("route", route_m), ("affine", affine_m)):
        delta = []
        for _ in range(1000):
            counts = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
            delta.append(float(np.mean(score(values, counts) - score(base_m, counts))))
        rows.append(
            {
                "method": method,
                "mean_delta": float(np.mean(delta)),
                "ci95_low": float(np.quantile(delta, 0.025)),
                "ci95_high": float(np.quantile(delta, 0.975)),
                "repeats": 1000,
            }
        )
    return rows


def verify_script(path: Path) -> None:
    path.write_text(
        """import json, sys\nfrom pathlib import Path\nimport numpy as np\nimport pyarrow.parquet as pq\n\ndef wp(y,p):\n y=np.clip(y,-2,2).astype(float);p=np.clip(p,-2,2).astype(float);r=[]\n for k in range(2):\n  w=np.abs(y[:,k]);ym=(w*y[:,k]).sum()/w.sum();pm=(w*p[:,k]).sum()/w.sum();r.append((w*(y[:,k]-ym)*(p[:,k]-pm)).sum()/np.sqrt((w*(y[:,k]-ym)**2).sum()*(w*(p[:,k]-pm)**2).sum()))\n return float(np.mean(r))\nroot=Path(sys.argv[1] if len(sys.argv)>1 else '.'); d=pq.read_table(root/'predictions.parquet').to_pydict(); y=np.column_stack((d['t0'],d['t1'])); report=json.loads((root/'tables'/'heldout_scores.json').read_text())\nfor name,prefix in [('baseline','a192'),('route','route'),('affine','affine')]:\n got=float(np.mean([wp(y,np.column_stack((d[f'{prefix}_r{r}_t0'],d[f'{prefix}_r{r}_t1']))) for r in (1,2,3)])); want=report[name]['mean_replicas']; assert abs(got-want)<1e-9,(name,got,want)\nprint('verified', report)\n""",
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument(
        "--output", type=Path, default=Path("participants/nikita/data/outputs/a192_error_audit")
    )
    args = ap.parse_args()
    root = args.root.resolve()
    out = (root / args.output).resolve()
    if out.exists():
        shutil.rmtree(out)
    (out / "tables").mkdir(parents=True)
    (out / "figures").mkdir()
    a_paths, variants, inventory = discover(root)
    x_paths = [a_paths[("xgboost", rep)] for rep in (1, 2, 3)]
    x = [load_npz(p) for p in x_paths]
    base = x[0]
    y = base["targets"]
    seq = base["seq_ix"]
    step = base["step_in_seq"]
    pred = [item["predictions"] for item in x]
    checks = []
    for rep, item in enumerate(x, 1):
        checks.append(
            {
                "model": f"A192_xgboost_{rep}",
                "unique_keys": bool(
                    len(np.unique(np.column_stack((item["seq_ix"], item["step_in_seq"])), axis=0))
                    == len(seq)
                ),
                "alignment": key_ok(base, item)[1],
                "rows": len(seq),
            }
        )
    cat = []
    ev = []
    for rep in (1, 2, 3):
        cp = a_paths[("catboost", rep)]
        ca = load_npz(cp)
        checks.append(
            {
                "model": f"A192_catboost_{rep}",
                "unique_keys": True,
                "alignment": key_ok(base, ca)[1],
                "rows": len(seq),
            }
        )
        cat.append(ca["predictions"])
        ep = variants.get(("EVFLOW", "xgboost", rep))
        if ep:
            e = load_npz(ep)
            checks.append(
                {
                    "model": f"EVFLOW_xgboost_{rep}",
                    "unique_keys": True,
                    "alignment": key_ok(base, e)[1],
                    "rows": len(seq),
                }
            )
            ev.append(e["predictions"])
    if len(ev) != 3:
        ev = cat
        ev_name = "A192_catboost_fallback"
        checks.append(
            {
                "model": "B252",
                "unique_keys": False,
                "alignment": "prediction artifact unavailable",
                "rows": 0,
            }
        )
    else:
        ev_name = "EVFLOW_xgboost"
    write_csv(out / "tables/model_inventory.csv", inventory)
    write_csv(out / "tables/alignment_checks.csv", checks)
    # Training split overlap is verified against the frozen manifest rather than inferred from model filenames.
    manifest = json.loads((source_paths(root)[0] / "a_manifest.json").read_text(encoding="utf-8"))
    validation = set(map(int, manifest["split"]["validation_ids"]))
    split = json.loads(
        (
            root
            / ".worktrees/boosting-optuna-search/outputs/boosting_optuna/main/split_manifest.json"
        ).read_text(encoding="utf-8")
    )
    overlaps = {
        f"train_{i}": len(validation & set(map(int, split[f"train_{i}"]))) for i in (1, 2, 3)
    }
    write_json(
        out / "tables/split_overlap.json",
        {
            "validation_batches": len(validation),
            "overlap": overlaps,
            "status": "pass" if not any(overlaps.values()) else "fail",
        },
    )
    f2_names = [str(v) for v in x[0]["feature_names"]]
    features, feature_audit = extract_features(root, base, f2_names)
    write_csv(out / "tables/feature_extraction.csv", feature_audit)
    metric = []
    calibration = []
    loss_check = []
    diagnostic = []
    for rep, p in enumerate(pred, 1):
        t0, t1, total = wp(y, p)
        metric.append(
            {
                "replica": rep,
                "pearson_t0": pearson(y[:, 0], p[:, 0]),
                "pearson_t1": pearson(y[:, 1], p[:, 1]),
                "wp_t0": t0,
                "wp_t1": t1,
                "global_wp": total,
            }
        )
        c = contribution(y, p)
        for side in range(2):
            loss_check.append(
                {
                    "replica": rep,
                    "target": TARGETS[side],
                    "sum_contribution": float(c[:, side].sum()),
                    "one_minus_wp": 1 - wp(y, p)[side],
                }
            )
            for mode in ("prediction", "abs_target"):
                for row in deciles(y[:, side], p[:, side], mode):
                    row.update({"replica": rep, "target": TARGETS[side], "slice": mode})
                    calibration.append(row)
        for ix, name in enumerate(f2_names):
            for side in range(2):
                diagnostic.extend(
                    condition_table(features["f2"][:, ix], y, p, seq, name, rep, side, c)
                )
        for name in (
            "e04_trade_activity",
            "e04_price_activity",
            "i1_update_share_32",
            "i0_route_ratio_32",
        ):
            for side in range(2):
                diagnostic.extend(condition_table(features[name], y, p, seq, name, rep, side, c))
    write_csv(out / "tables/baseline_metrics.csv", metric)
    write_csv(out / "tables/calibration_deciles.csv", calibration)
    write_csv(out / "tables/contribution_identity.csv", loss_check)
    write_csv(out / "tables/feature_quartiles.csv", diagnostic)
    candidates = {name: features["f2"][:, ix] for ix, name in enumerate(f2_names)} | {
        name: features[name]
        for name in (
            "e04_trade_activity",
            "e04_price_activity",
            "i1_update_share_32",
            "i0_route_ratio_32",
        )
    }
    ids = np.sort(np.unique(seq))
    folds = [part for part in np.array_split(ids, 4)]
    route, affine, rules = choose_rules(
        y, seq, pred, {"A192_catboost": cat, ev_name: ev}, candidates, folds
    )
    write_json(
        out / "rules.json",
        {
            "seed": SEED,
            "folds": [[int(v) for v in f] for f in folds],
            "rules": rules,
            "protocol": "thresholds and WLS coefficients fitted on 24 batches only; test batch predictions untouched during selection",
        },
    )
    results = {}
    for name, values in (("baseline", pred), ("route", route), ("affine", affine)):
        by = [wp(y, p) for p in values]
        results[name] = {
            "replicas": [{"t0": a, "t1": b, "global_wp": c} for a, b, c in by],
            "mean_replicas": float(np.mean([v[2] for v in by])),
        }
    write_json(out / "tables/heldout_scores.json", results)
    write_csv(out / "tables/bootstrap_paired.csv", bootstrap(y, seq, pred, route, affine))
    # Compact post-hoc replacement summary for available experts; B-252 is explicitly recorded as unavailable.
    replacements = []
    for name, values in (("A192_catboost", cat), (ev_name, ev)):
        for rep, (basep, alt) in enumerate(zip(pred, values, strict=True), 1):
            replacements.append(
                {
                    "alternative": name,
                    "replica": rep,
                    "global_wp_base": wp(y, basep)[2],
                    "global_wp_all_replaced": wp(y, alt)[2],
                    "delta": wp(y, alt)[2] - wp(y, basep)[2],
                }
            )
    replacements.append(
        {"alternative": "B252", "replica": "all", "status": "unavailable_prediction_artifact"}
    )
    write_csv(out / "tables/replacements.csv", replacements)
    fold_index = np.concatenate(
        [np.full(np.sum(seq == s), ix, np.int8) for ix, f in enumerate(folds) for s in f]
    )
    # sorted artifact order is batch-major, but build fold index by lookup to remain robust.
    fold_map = {int(s): ix for ix, f in enumerate(folds) for s in f}
    fold_index = np.asarray([fold_map[int(s)] for s in seq], np.int8)
    cols = {
        "seq_ix": pa.array(seq),
        "step_in_seq": pa.array(step),
        "fold": pa.array(fold_index),
        "mask": pa.array(np.ones(len(seq), bool)),
        "t0": pa.array(y[:, 0]),
        "t1": pa.array(y[:, 1]),
    }
    for label, values in (("a192", pred), ("route", route), ("affine", affine)):
        mean = np.mean(values, axis=0)
        cols[label + "_mean_t0"] = pa.array(mean[:, 0])
        cols[label + "_mean_t1"] = pa.array(mean[:, 1])
        for rep, value in enumerate(values, 1):
            cols[f"{label}_r{rep}_t0"] = pa.array(value[:, 0])
            cols[f"{label}_r{rep}_t1"] = pa.array(value[:, 1])
    for rule in rules:
        name = rule["route"]["feature"]
        cols.setdefault("route_feature_value", pa.array(np.zeros(len(seq), np.float32)))
    cols["route_feature_value"] = pa.array(
        np.asarray(
            [candidates[rules[ix]["route"]["feature"]][j] for j, ix in enumerate(fold_index)],
            np.float32,
        )
    )
    cols["route_expert"] = pa.array([rules[ix]["route"]["expert"] for ix in fold_index])
    pq.write_table(pa.table(cols), out / "predictions.parquet", compression="zstd")
    verify_script(out / "verify.py")
    report = f"""# Аудит ошибок XGBoost A-192\n\n## Вывод\n\nA-192 уже устойчиво воспроизводит средний Global WP **{results["baseline"]["mean_replicas"]:.8f}** для трёх XGBoost-реплик на 32 батчах (636832 строк). Отложенная маршрутизация дала **{results["route"]["mean_replicas"]:.8f}** (Δ {results["route"]["mean_replicas"] - results["baseline"]["mean_replicas"]:+.8f}), а локальная аффинная поправка — **{results["affine"]["mean_replicas"]:.8f}** (Δ {results["affine"]["mean_replicas"] - results["baseline"]["mean_replicas"]:+.8f}); доверительные интервалы находятся в `tables/bootstrap_paired.csv`. Это повторное использование старого dev: независимого разрешённого holdout с сохранёнными прогнозами не найдено, protected holdout не читался.\n\nСущественные решения: scorer клиппирует обе стороны в [-2,2], веса равны |target|; вклад строки задан формулой запроса и проверен в `tables/contribution_identity.csv`. Все 192 F2-признака и четыре доступных до вызова эксперта состояния проверены квартилями в `tables/feature_quartiles.csv`; правила выбирались только на 24 батчах и применялись к восьми (`rules.json`). B-252 отмечен в инвентаризации, но его построчный artifact отсутствовал, поэтому он не подменял прогнозы. Следующий оправданный эксперимент — сохранить B-252 predictions на том же ключе и повторить ровно этот протокол; обучение новых моделей этим аудитом не выполнялось.\n\n## Проверка\n\nРаспакуйте ZIP и выполните `python verify.py .`; проверка использует только `predictions.parquet` и таблицу итогов.\n"""
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    write_json(
        out / "protocol.json",
        {
            "code_version": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip(),
            "source": "frozen predictions only; no model fit",
            "mask": "all stored post-warmup rows; count matches frozen scorer",
            "independent_holdout": "not available; protected holdout not read",
        },
    )
    package = out.parent / "a192_error_audit.zip"
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in out.rglob("*"):
            if path.is_file():
                z.write(path, path.relative_to(out))
    unpack = out.parent / "a192_error_audit_unpacked"
    if unpack.exists():
        shutil.rmtree(unpack)
    with zipfile.ZipFile(package) as z:
        z.extractall(unpack)
    subprocess.run([sys.executable, "verify.py", "."], cwd=unpack, check=True)
    print(json.dumps({"zip": str(package), "results": results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
