"""Export existing phase-study data and frozen models into a compact ML bundle.

This is an extraction/validation utility only.  It does not fit models or run
new scientific experiments.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import zipfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / ".worktrees/boosting-optuna-search/outputs"
A_DIR = WORK / "f2_multioutput_core_retraining_tie_aware/n192"
B_DIR = WORK / "feature_ab_36_combo_b252"
CACHE = ROOT / "participants/nikita/data/outputs/phase_behavior_raw_cache"
OUT_BASE = ROOT / "participants/nikita/data/outputs"
OUT = OUT_BASE / "phase_ml_source_bundle"
ZIP = OUT_BASE / "phase_ml_source_bundle.zip"
SPLIT = WORK / "boosting_optuna/main/split_manifest.json"
WARMUP = 99
SAMPLE_ROWS = int(os.environ.get("PHASE_BUNDLE_SAMPLE_ROWS", "30000"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def pred_paths(base: Path):
    for algorithm in ("xgboost", "catboost"):
        for replica in (1, 2, 3):
            yield algorithm, replica, base / f"{algorithm}_train_{replica}/validation_predictions.npz"


def load_predictions():
    base_path = A_DIR / "xgboost_train_1/validation_predictions.npz"
    base = np.load(base_path, allow_pickle=False)
    seq = base["seq_ix"].astype(np.int64, copy=False)
    step = base["step_in_seq"].astype(np.int32, copy=False)
    targets = base["targets"].astype(np.float32, copy=False)
    names = [str(x) for x in base["feature_names"]]
    predictions: dict[str, np.ndarray] = {}
    sources = []
    for family, folder in (("a192", A_DIR), ("b252", B_DIR)):
        for algorithm, replica, path in pred_paths(folder):
            if not path.exists():
                continue
            z = np.load(path, allow_pickle=False)
            if not np.array_equal(z["seq_ix"], seq):
                raise RuntimeError(f"seq_ix mismatch: {path}")
            if not np.array_equal(z["step_in_seq"], step):
                raise RuntimeError(f"step_in_seq mismatch: {path}")
            if not np.array_equal(z["targets"], targets):
                raise RuntimeError(f"targets mismatch: {path}")
            key = f"{family}_{algorithm}_r{replica}"
            predictions[key] = z["predictions"].astype(np.float32, copy=False)
            sources.append({"name": key, "source": str(path.relative_to(ROOT)), "sha256": sha256(path)})
    expected = {f"{family}_{algorithm}_r{replica}" for family in ("a192", "b252") for algorithm in ("xgboost", "catboost") for replica in (1, 2, 3)}
    if set(predictions) != expected:
        raise RuntimeError(f"missing saved prediction sets: {sorted(expected - set(predictions))}")
    return seq, step, targets, names, predictions, sources


def load_phase_arrays(seq: np.ndarray):
    starts = np.r_[True, seq[1:] != seq[:-1]]
    f2_order = seq[starts]
    feature_parts, phase_parts, state_parts = [], [], []
    for sid in f2_order:
        path = CACHE / f"seq_{int(sid)}.npz"
        z = np.load(path, allow_pickle=False)
        feature_parts.append(z["feat"].astype(np.float32, copy=False))
        phase_parts.append(z["phase"].astype(str))
        state_parts.append(z["state"].astype(np.float32, copy=False))
    features = np.concatenate(feature_parts)
    phase = np.concatenate(phase_parts)
    state = np.concatenate(state_parts).astype(np.float32, copy=False)
    if features.shape != (len(seq), 192) or len(phase) != len(seq) or state.shape != (len(seq), 4):
        raise RuntimeError("phase cache shape/alignment mismatch")
    return features, phase, state, f2_order


def market_dynamics(seq: np.ndarray, state: np.ndarray):
    price, path32, efficiency32, largest_share32 = state.T
    move1 = np.zeros(len(seq), np.float32)
    displacement32 = np.zeros(len(seq), np.float32)
    new_seq = np.r_[True, seq[1:] != seq[:-1]]
    for a in np.flatnonzero(new_seq):
        b = np.flatnonzero(new_seq & (np.arange(len(seq)) > a))
        b = int(b[0]) if len(b) else len(seq)
        p = price[a:b]
        move1[a + 1:b] = np.diff(p)
        if len(p) > 32:
            displacement32[a + 32:b] = p[32:] - p[:-32]
    direction = np.where((path32 > 1e-8) & (efficiency32 >= 0.5), np.sign(displacement32), 0).astype(np.int8)
    state_change = np.r_[True, (seq[1:] != seq[:-1]) | (direction[1:] != direction[:-1])]
    return move1, displacement32, direction, state_change


def write_rows(seq, step, targets, predictions, phase, state):
    move1, displacement32, direction, state_change = market_dynamics(seq, state)
    data = {
        "seq_ix": seq,
        "step_in_seq": step,
        "evaluation_mask": np.ones(len(seq), dtype=bool),
        "t0": targets[:, 0],
        "t1": targets[:, 1],
        "price_i0_median22": state[:, 0],
        "abs_path_32": state[:, 1],
        "directional_efficiency_32": state[:, 2],
        "largest_step_share_32": state[:, 3],
        "price_move_1": move1,
        "signed_displacement_32": displacement32,
        "direction_32": direction,
        "state_change": state_change,
        "phase": pa.array(phase).dictionary_encode(),
    }
    for key, values in predictions.items():
        data[f"pred_{key}_t0"] = values[:, 0]
        data[f"pred_{key}_t1"] = values[:, 1]
    table = pa.table(data)
    pq.write_table(table, OUT / "data/dev32_rows.parquet", compression="zstd", compression_level=22, row_group_size=65536)


def choose_sample(seq, step, targets, predictions, phase, sample_rows: int):
    rng = np.random.default_rng(20261104)
    n = len(seq)
    flags = np.zeros(n, np.uint8)
    selected = np.zeros(n, bool)

    def add(indices, flag, limit):
        indices = np.asarray(indices, dtype=np.int64)
        indices = indices[~selected[indices]]
        if len(indices) > limit:
            indices = rng.choice(indices, size=limit, replace=False)
        selected[indices] = True
        flags[indices] |= flag

    # Starts, ends and reversals are explicit phase labels from the saved causal analysis.
    event = np.flatnonzero(np.isin(phase, ["start", "end", "reversal"]))
    add(event, 1, min(8000, sample_rows // 3))

    # Large errors use the primary frozen A-192 XGBoost replica.
    p = predictions["a192_xgboost_r1"]
    error = np.mean(np.abs(targets - p), axis=1)
    add(np.argpartition(error, -min(6000, n))[-min(6000, n):], 2, min(6000, sample_rows // 4))

    # Adjacent rows after sorting by both predictions: closest predictions with divergent targets.
    order = np.lexsort((p[:, 1], p[:, 0]))
    left, right = order[:-1], order[1:]
    pred_dist = np.linalg.norm(p[right] - p[left], axis=1)
    target_dist = np.linalg.norm(targets[right] - targets[left], axis=1)
    score = target_dist / np.maximum(pred_dist, np.float32(1e-7))
    candidates = np.unique(np.r_[left[np.argpartition(score, -6000)[-6000:]], right[np.argpartition(score, -6000)[-6000:]]])
    add(candidates, 4, min(6000, sample_rows // 4))

    # Ordinary rows are filled evenly across sequences, then globally if needed.
    ids = np.unique(seq)
    per_seq = max(1, (sample_rows - int(selected.sum())) // len(ids))
    for sid in ids:
        ordinary = np.flatnonzero((seq == sid) & ~selected & ~np.isin(phase, ["start", "end", "reversal"]) & (error < np.quantile(error, 0.9)))
        add(ordinary, 8, min(per_seq, len(ordinary)))
    remain = sample_rows - int(selected.sum())
    if remain > 0:
        add(np.flatnonzero(~selected), 8, remain)
    indices = np.flatnonzero(selected)
    if len(indices) != sample_rows:
        raise RuntimeError(f"sample selection produced {len(indices)} rows, expected {sample_rows}")
    return indices, flags[indices]


def write_feature_sample(seq, step, targets, predictions, phase, features, names):
    indices, flags = choose_sample(seq, step, targets, predictions, phase, SAMPLE_ROWS)
    data = {
        "seq_ix": seq[indices],
        "step_in_seq": step[indices],
        "selection_flags": flags,
        "phase": pa.array(phase[indices]).dictionary_encode(),
        "t0": targets[indices, 0],
        "t1": targets[indices, 1],
        "a192_xgboost_r1_t0": predictions["a192_xgboost_r1"][indices, 0],
        "a192_xgboost_r1_t1": predictions["a192_xgboost_r1"][indices, 1],
    }
    for i, name in enumerate(names):
        data[name] = features[indices, i]
    pq.write_table(pa.table(data), OUT / "data/f2_192_sample.parquet", compression="zstd", compression_level=22, row_group_size=8192)
    write_json(OUT / "metadata/ordered_columns.json", names)
    write_json(OUT / "metadata/f2_selection.json", {
        "rows": len(indices), "seed": 20261104,
        "flags": {"1": "phase start/end/reversal", "2": "large A-192 XGBoost replica-1 error", "4": "nearby two-output predictions with divergent targets", "8": "ordinary stratified row"},
        "deduplication": "one row once; earlier categories take precedence; flags are bit values",
        "source_universe": "all 636832 post-warmup rows in the 32 saved dev batches (one seq each)",
    })


def copy_models(features, names, predictions):
    import xgboost as xgb

    records = []
    # B-252 predictions are retained, but its optional checkpoints are the
    # first items dropped after the required 20k-row fallback to stay below
    # the strict decimal 100 MB transport limit.
    for family, folder in (("a192", A_DIR),):
        for replica in (1,):
            src = folder / f"xgboost_train_{replica}/model_multioutput.json"
            if not src.exists():
                continue
            dst = OUT / f"models/{family}_xgboost_r{replica}.json"
            shutil.copy2(src, dst)
            booster = xgb.Booster()
            booster.load_model(dst)
            check_rows = np.arange(min(4096, len(features)))
            replay = booster.predict(xgb.DMatrix(features[check_rows], feature_names=names))
            saved = predictions[f"{family}_xgboost_r{replica}"][check_rows]
            max_abs = float(np.max(np.abs(replay.astype(np.float32) - saved)))
            if max_abs > 1e-5:
                raise RuntimeError(f"model/prediction mismatch for {family} r{replica}: {max_abs}")
            records.append({"name": f"{family}_xgboost_r{replica}", "file": str(dst.relative_to(OUT)).replace("\\", "/"), "sha256": sha256(dst), "prediction_columns": [f"pred_{family}_xgboost_r{replica}_t0", f"pred_{family}_xgboost_r{replica}_t1"], "replay_check_rows": len(check_rows), "replay_max_abs_error": max_abs})
    return records


def write_metadata(seq, step, names, prediction_sources, model_records, f2_order):
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    sorted_ids = sorted(map(int, np.unique(seq)))
    scorer = {
        "name": "global clipped weighted Pearson",
        "clip": [-2.0, 2.0],
        "per_target": "clip y and p; weights=abs(clipped y); weighted covariance divided by sqrt(weighted variances)",
        "aggregation": "arithmetic mean of t0 and t1 correlations over all evaluation_mask=true rows; not mean-by-sequence",
    }
    provenance = {
        "data_source": "data/train.parquet; exact dev rows and targets are persisted here from the saved validation prediction artifacts",
        "row_order": "the original saved F2 validation_predictions.npz order; contiguous sequence blocks listed in f2_order",
        "warmup": WARMUP,
        "evaluation_rows": len(seq),
        "dev_sequences": [int(x) for x in f2_order],
        "phase_study_discovery_sequences": sorted_ids[:16],
        "phase_study_verification_sequences": sorted_ids[16:],
        "model_selection_sequences": [int(x) for x in split["validation_ids"]],
        "model_selection_note": "the same 32 dev batches (one seq each) were used by the saved Optuna/model-comparison workflow; the later 16/16 phase split is exploratory, not an independent model holdout",
        "training_sequences_by_replica": {f"train_{i}": [int(x) for x in split[f"train_{i}"]] for i in (1, 2, 3)},
        "training_rows_per_sequence": split["train_rows_per_sequence"],
        "training_steps": split["train_steps"],
        "split_sha256": split["sha256"],
        "feature_count": len(names),
    }
    streams = {
        "source": "saved phase_behavior_raw_cache state arrays; causal and sequence-local",
        "price_i0_median22": "row median of raw i0_p0..i0_p21",
        "abs_path_32": "sum(abs(diff(price))) over the trailing 32 one-step moves",
        "directional_efficiency_32": "abs(price[t]-price[t-32]) / abs_path_32; zero when path is zero",
        "largest_step_share_32": "max(abs(one-step move)) in trailing 32 / abs_path_32",
        "derived_columns": {
            "price_move_1": "price[t]-price[t-1] within sequence",
            "signed_displacement_32": "price[t]-price[t-32] within sequence",
            "direction_32": "sign(displacement) iff path>1e-8 and efficiency>=0.5, else 0",
            "state_change": "first row of sequence or direction_32 differs from prior row",
            "phase": "rest/corridor/start/continue/end/reversal from current direction and previous direction",
        },
    }
    versions = {name: package_version(name) for name in ("numpy", "pyarrow", "xgboost", "catboost")}
    write_json(OUT / "metadata/scorer_split_provenance.json", {"scorer": scorer, "split_and_provenance": provenance, "market_streams": streams, "library_versions": versions, "models": model_records, "prediction_sources": prediction_sources})


VERIFY_SOURCE = r'''from pathlib import Path
import hashlib, json, sys, zipfile

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
errors = []
for item in manifest["files"]:
    p = root / item["path"]
    if not p.is_file(): errors.append(f"missing: {item['path']}"); continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != item["sha256"]: errors.append(f"sha256: {item['path']}")
    if p.stat().st_size != item["bytes"]: errors.append(f"size: {item['path']}")
if errors:
    print("FAIL\n" + "\n".join(errors)); sys.exit(1)
try:
    import pyarrow.parquet as pq
    rows = pq.read_metadata(root / "data/dev32_rows.parquet").num_rows
    sample = pq.read_metadata(root / "data/f2_192_sample.parquet").num_rows
    if rows != manifest["dev_rows"]: errors.append(f"dev rows: {rows}")
    if sample != manifest["f2_sample_rows"]: errors.append(f"sample rows: {sample}")
except ImportError:
    print("OK: hashes and sizes; install pyarrow for Parquet row-count checks"); sys.exit(0)
if errors:
    print("FAIL\n" + "\n".join(errors)); sys.exit(1)
print(f"OK: {len(manifest['files'])} files, {rows} dev rows, {sample} F2 rows")
'''


def finalize(seq):
    (OUT / "verify.py").write_text(VERIFY_SOURCE, encoding="utf-8")
    files = []
    for path in sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "manifest.json"):
        files.append({"path": str(path.relative_to(OUT)).replace("\\", "/"), "bytes": path.stat().st_size, "sha256": sha256(path)})
    write_json(OUT / "manifest.json", {"format": 1, "dev_rows": len(seq), "f2_sample_rows": SAMPLE_ROWS, "files": files})
    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(p for p in OUT.rglob("*") if p.is_file()):
            zf.write(path, Path(OUT.name) / path.relative_to(OUT))


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for sub in ("data", "metadata", "models"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    seq, step, targets, names, predictions, prediction_sources = load_predictions()
    features, phase, state, f2_order = load_phase_arrays(seq)
    write_rows(seq, step, targets, predictions, phase, state)
    write_feature_sample(seq, step, targets, predictions, phase, features, names)
    models = copy_models(features, names, predictions)
    write_metadata(seq, step, names, prediction_sources, models, f2_order)
    finalize(seq)
    print(json.dumps({"zip": str(ZIP), "bytes": ZIP.stat().st_size, "sample_rows": SAMPLE_ROWS}, ensure_ascii=False))


if __name__ == "__main__":
    main()
