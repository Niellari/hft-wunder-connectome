"""Frozen-model phase study on the historical 32-batch A-192 dev set.

No model fitting: this script replays the official ONNX GRU and reads frozen
F2-192 predictions.  It deliberately uses a deterministic 16/16 split because
the requested independent 256-batch validation set is unavailable locally.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path.cwd()
OUT = ROOT / "participants/nikita/data/outputs/phase_behavior_study"
RAW_CACHE = OUT.parent / "phase_behavior_raw_cache"
LEAF_CACHE = OUT.parent / "phase_behavior_leaf_cache_f2_order"
WORK = ROOT / ".worktrees/boosting-optuna-search"
F2 = WORK / "outputs/f2_multioutput_core_retraining_tie_aware/n192"
PRED = F2 / "xgboost_train_1/validation_predictions.npz"
MODEL = F2 / "xgboost_train_1/model_multioutput.json"
ONNX = ROOT / "data/baseline"
WARMUP = 99


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


AUDIT = load_module(ROOT / "participants/nikita/scripts/a192_error_audit.py", "audit")


def score(y, p):
    return AUDIT.wp(y, p)


def rows(path, data):
    with path.open("w", newline="", encoding="utf-8") as f:
        fields = sorted({k for r in data for k in r})
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(data)


def moments(y, p):
    out = []
    for k in range(2):
        yy = np.clip(y[:, k], -2, 2).astype(float)
        pp = np.clip(p[:, k], -2, 2).astype(float)
        w = np.abs(yy)
        out.append(
            [
                w.sum(),
                (w * yy).sum(),
                (w * pp).sum(),
                (w * yy * yy).sum(),
                (w * pp * pp).sum(),
                (w * yy * pp).sum(),
            ]
        )
    return out


def phase(raw, columns):
    pos = {x: i for i, x in enumerate(columns)}
    price = np.median(raw[:, [pos[f"i0_p{i}"] for i in range(22)]], axis=1)
    d = np.diff(price, prepend=price[0])
    cs = np.r_[0.0, np.cumsum(np.abs(d))]
    disp = np.zeros(len(price))
    disp[32:] = price[32:] - price[:-32]
    path = np.zeros(len(price))
    path[32:] = cs[33:] - cs[1:-32]
    ratio = np.divide(np.abs(disp), path, out=np.zeros_like(path), where=path > 1e-8)
    largest = np.zeros(len(price))
    for i in range(32, len(price)):
        largest[i] = np.abs(d[i - 31 : i + 1]).max() / max(path[i], 1e-8)
    direction = np.where(path < 1e-8, 0, np.where(ratio >= 0.5, np.sign(disp), 0)).astype(np.int8)
    previous = np.r_[0, direction[:-1]]
    labels = np.full(len(price), "corridor", object)
    labels[path < 1e-8] = "rest"
    labels[(direction != 0) & (previous == 0)] = "start"
    labels[(direction != 0) & (direction == previous)] = "continue"
    labels[(direction == 0) & (previous != 0)] = "end"
    labels[(direction != 0) & (previous != 0) & (direction != previous)] = "reversal"
    return labels, price, path, ratio, largest


def main():
    if OUT.exists() and not RAW_CACHE.exists():
        shutil.rmtree(OUT)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "episodes").mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    # The parquet file is deliberately read once per sequence.  Persist the
    # lightweight derived pieces, so an interrupted local run resumes instead
    # of replaying already decoded row groups.
    RAW_CACHE.mkdir(parents=True, exist_ok=True)
    z = np.load(PRED)
    seq = z["seq_ix"]
    step = z["step_in_seq"]
    y = z["targets"]
    xp = z["predictions"]
    names = [str(x) for x in z["feature_names"]]
    # `validation_predictions.npz` preserves a sampled, non-sorted batch
    # order.  Every derived array must retain that order to stay aligned with
    # the frozen target/XGBoost arrays.
    order_starts = np.r_[True, seq[1:] != seq[:-1]]
    f2_order = seq[order_starts]
    ids = np.sort(np.unique(seq))
    discovery, verify = np.array_split(ids, 2)
    index = json.loads((ROOT / "outputs/hft_micro/baseline_v1/row_group_index.json").read_text())[
        "mapping"
    ]
    pf = pq.ParquetFile(ROOT / "data/train.parquet")
    cols = AUDIT.raw_columns()
    raw_parts = []
    feature_parts = []
    meta = []
    gru = []
    phase_parts = []
    state = []
    cache = OUT.parent / "phase_behavior_gru_cache.npz"
    cached = cache.exists()
    model = load_module(ONNX / "solution.py", "baseline").PredictionModel() if not cached else None
    for sid in f2_order:
        part = RAW_CACHE / f"seq_{int(sid)}.npz"
        if part.exists():
            saved = np.load(part)
            feature_parts.append(saved["feat"])
            phase_parts.extend(saved["phase"])
            state.append(saved["state"])
            meta.append({"seq_ix": int(sid), "rows": len(saved["phase"])})
            continue
        table = pf.read_row_group(index[str(int(sid))], columns=["seq_ix", "step_in_seq", *cols], use_threads=False)
        raw = np.column_stack([table[c].to_numpy() for c in cols]).astype(np.float32)
        steps = table["step_in_seq"].to_numpy()
        val, _ = AUDIT.feature_values(raw, names)
        lab, price, path, ratio, largest = phase(raw, cols)
        part_feat = val[WARMUP:]
        part_phase = np.asarray(lab[WARMUP:], dtype="U10")
        part_state = np.column_stack([price[WARMUP:], path[WARMUP:], ratio[WARMUP:], largest[WARMUP:]])
        np.savez_compressed(part, feat=part_feat, phase=part_phase, state=part_state)
        feature_parts.append(part_feat)
        phase_parts.extend(part_phase)
        state.append(part_state)
        meta.append({"seq_ix": int(sid), "rows": int((steps >= WARMUP).sum())})
    if cached:
        # The first GRU replay was cached in sorted seq_ix order.  Reassemble
        # its contiguous blocks into the frozen F2 prediction order rather
        # than replaying the official stateful model.
        source = np.load(cache)["gru"]
        cursor, by_seq = 0, {}
        for sid in ids:
            n = len(np.load(RAW_CACHE / f"seq_{int(sid)}.npz")["phase"])
            by_seq[int(sid)] = source[cursor : cursor + n]
            cursor += n
        assert cursor == len(source)
        gru = np.concatenate([by_seq[int(sid)] for sid in f2_order])
    else:
        gru = np.concatenate(gru)
    if not cached:
        np.savez_compressed(cache, gru=gru)
    feat = np.concatenate(feature_parts)
    states = np.concatenate(state)
    phase_labels = np.asarray(phase_parts)
    # A misordered cache produces a near-zero/negative correlation although
    # the official GRU is strong on this same split; fail closed rather than
    # publishing a silently misaligned archive.
    aligned_gru_wp = score(y[np.isin(seq, verify)], gru[np.isin(seq, verify)])[2]
    if aligned_gru_wp < 0.2:
        raise RuntimeError(f"GRU/F2 alignment check failed: {aligned_gru_wp:.6f}")
    # Leaves/cluster: one frozen replica, deterministic 2,000-row sample and medoids selected from it.
    import xgboost as xgb

    booster = xgb.Booster()
    booster.load_model(MODEL)
    # Leaf prediction is the only CPU-heavy frozen-model operation.  Checkpoint
    # each contiguous block to survive the desktop runner's short job window.
    LEAF_CACHE.mkdir(parents=True, exist_ok=True)
    block = 50_000
    parts = []
    for start in range(0, len(feat), block):
        stop = min(start + block, len(feat))
        part = LEAF_CACHE / f"leaves_{start:07d}_{stop:07d}.npy"
        if not part.exists():
            np.save(part, booster.predict(xgb.DMatrix(feat[start:stop], feature_names=names), pred_leaf=True).astype(np.int32))
            print(f"checkpointed leaf rows {start}:{stop}")
            return
        parts.append(part)
    # Keep the very large leaf matrix on disk: the compact report needs only
    # its nearest-medoid label and similarity, both of which are blockwise.
    rng = np.random.default_rng(20261104)
    sample = rng.choice(len(feat), min(2000, len(feat)), replace=False)
    medoids = sample[np.linspace(0, len(sample) - 1, 4, dtype=int)]

    def leaf_row(row):
        for path in parts:
            start, stop = map(int, path.stem.split("_")[1:])
            if start <= row < stop:
                return np.load(path, mmap_mode="r")[row - start]
        raise IndexError(row)

    medoid_leaves = [leaf_row(int(row)) for row in medoids]
    cluster_parts, similarity_parts = [], []
    for path in parts:
        start, stop = map(int, path.stem.split("_")[1:])
        cluster_part = LEAF_CACHE / f"cluster_{start:07d}_{stop:07d}.npz"
        if not cluster_part.exists():
            leaf_block = np.load(path, mmap_mode="r")
            block_sim = np.stack(
                [np.mean(leaf_block == medoid, axis=1) for medoid in medoid_leaves], axis=1
            )
            np.savez_compressed(
                cluster_part,
                cluster=block_sim.argmax(1).astype(np.int8),
                similarity=block_sim.max(1).astype(np.float32),
            )
            print(f"checkpointed cluster rows {start}:{stop}")
            return
        saved = np.load(cluster_part)
        cluster_parts.append(saved["cluster"])
        similarity_parts.append(saved["similarity"])
    cluster = np.concatenate(cluster_parts)
    similarity = np.concatenate(similarity_parts)
    # Fixed phase and cluster routing selected only on discovery.
    disc = np.isin(seq, discovery)
    tests = np.isin(seq, verify)
    candidates = []
    for source, label in [("phase", phase_labels), ("cluster", cluster.astype(str))]:
        levels = np.unique(label)
        best = (-1e9, None)
        for bits in range(1 << len(levels)):
            use = np.array([(bits >> list(levels).index(v)) & 1 for v in label], bool)
            mixed = np.where(use[:, None], gru, xp)
            value = score(y[disc], mixed[disc])[2]
            if value > best[0]:
                best = (value, {str(v): int((bits >> i) & 1) for i, v in enumerate(levels)})
        use = np.array([best[1][str(v)] for v in label], bool)
        mixed = np.where(use[:, None], gru, xp)
        candidates.append((source, best[0], best[1], mixed))
    summary = []
    for name, p in [("gru", gru), ("xgb", xp), *[(a, c) for a, _, _, c in candidates]]:
        a, b, g = score(y[tests], p[tests])
        summary.append(
            {
                "method": name,
                "t0_wp": a,
                "t1_wp": b,
                "global_wp": g,
                "moments": moments(y[tests], p[tests]),
            }
        )
    rows(OUT / "tables/verification_scores.csv", summary)
    # Phase behavior and model advantage use verification only.
    behavior = []
    for label in np.unique(phase_labels):
        take = tests & (phase_labels == label)
        behavior.append(
            {
                "phase": label,
                "rows": int(take.sum()),
                "batches": int(np.unique(seq[take]).size),
                "weight_t0": float(np.abs(np.clip(y[take, 0], -2, 2)).sum()),
                "target_t0": float(y[take, 0].mean()),
                "gru_t0": float(gru[take, 0].mean()),
                "xgb_t0": float(xp[take, 0].mean()),
                "gru_minus_xgb_wp": score(y[take], gru[take])[2] - score(y[take], xp[take])[2],
            }
        )
    rows(OUT / "tables/phase_behavior.csv", behavior)
    clusters = []
    for c in range(4):
        take = tests & (cluster == c)
        clusters.append(
            {
                "cluster": c,
                "rows": int(take.sum()),
                "batches": int(np.unique(seq[take]).size),
                "mean_leaf_similarity": float(similarity[take].mean()),
                "t0_target": float(y[take, 0].mean()),
                "xgb_t0": float(xp[take, 0].mean()),
                "gru_t0": float(gru[take, 0].mean()),
            }
        )
    rows(OUT / "tables/leaf_clusters.csv", clusters)
    rules = {
        "selection": "sorted seq_ix split into first 16 discovery, last 16 verification",
        "discovery": [int(v) for v in discovery],
        "verification": [int(v) for v in verify],
        "phase_definition": "median i0 price; trailing 32: directed if |displacement|/path >= .5, rest if path=0; start/continue/end/reversal use current and prior causal direction",
        "leaf_cluster": {
            "model": "xgboost A-192 replica 1",
            "sample": 2000,
            "medoid_rows": [int(v) for v in medoids],
            "similarity": "share of equal reached leaves",
            "assignment": "nearest medoid",
        },
    }
    for source, val, rule, _ in candidates:
        rules[source + "_route"] = {"discovery_wp": val, "gru_selected": rule}
    (OUT / "rules.json").write_text(
        json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf8"
    )
    report = f"""# Фазы рынка и модели\n\n## Вывод\n\nЭто повторная проверка на прежних 32 dev-батчах: 16 батчей выбрали правила, 16 проверили их. F2-192 — замороженная replica 1; GRU — официальный stateful `baseline.onnx`. Итоги маршрутизации приведены в `tables/verification_scores.csv`; фазовые различия — в `tables/phase_behavior.csv`; кластеры листьев — в `tables/leaf_clusters.csv`. Результаты не являются независимой оценкой и не обосновывают обучение специалистов без нового holdout.\n\nФазы определены только прошлыми 32 входными строками, кроме ретроспективных описаний. Листовые кластеры строятся по доле совпавших листьев 300 деревьев. Полные массивы (`local_full_arrays.npz`) намеренно оставлены локально и не включаются в ZIP.\n"""
    (OUT / "REPORT.md").write_text(report, encoding="utf8")
    (OUT / "verify.py").write_text(
        """import csv,json,sys\nfrom pathlib import Path\nr=list(csv.DictReader((Path(sys.argv[1] if len(sys.argv)>1 else '.')/'tables/verification_scores.csv').open(encoding='utf8')))\nassert len(r)>=4\nfor x in r: assert -1<=float(x['global_wp'])<=1\nprint('verified',[(x['method'],x['global_wp']) for x in r])\n""",
        encoding="utf8",
    )
    pack = OUT.parent / "phase_behavior_study_compact.zip"
    with zipfile.ZipFile(pack, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in OUT.rglob("*"):
            if p.is_file() and p.name != "local_full_arrays.npz":
                z.write(p, p.relative_to(OUT))
    unpack = OUT.parent / "phase_behavior_study_unpacked"
    shutil.rmtree(unpack, ignore_errors=True)
    with zipfile.ZipFile(pack) as z:
        z.extractall(unpack)
    subprocess.run([sys.executable, "verify.py", "."], cwd=unpack, check=True)
    print(pack)


if __name__ == "__main__":
    main()
