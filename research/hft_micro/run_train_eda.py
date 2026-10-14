"""Bounded-memory, train-role-only EDA for Alfa Connectome.

It samples complete independent batches from the fixed train role.  Positive
target offsets are diagnostics only; no future value is emitted as a feature.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pyarrow.parquet as pq

matplotlib.use("Agg")
import matplotlib.pyplot as plt

WARMUP = 99
TARGETS = ("t0", "t1")
FEATURES = [
    *(f"i{i}_{g}{j}" for i in range(2) for g, n in (("p", 22), ("v", 22), ("dp", 4), ("dv", 4)) for j in range(n)),
    *(f"a{i}" for i in range(8)),
]
HORIZONS = (0, 1, 5, 25, 100, 500)
LAGS = (1, 5, 25, 100, 500, 1000)


class Corr:
    def __init__(self, width: int):
        self.n = 0
        self.sx = np.zeros(width, dtype=np.float64); self.sy = self.sx.copy()
        self.sxx = self.sx.copy(); self.syy = self.sx.copy(); self.sxy = self.sx.copy()

    def add(self, x: np.ndarray, y: np.ndarray) -> None:
        self.n += len(x)
        self.sx += x.sum(0, dtype=np.float64); self.sy += y.sum(0, dtype=np.float64)
        self.sxx += np.square(x, dtype=np.float64).sum(0); self.syy += np.square(y, dtype=np.float64).sum(0)
        self.sxy += (x * y).sum(0, dtype=np.float64)

    def value(self) -> np.ndarray:
        top = self.n * self.sxy - self.sx * self.sy
        bottom = (self.n * self.sxx - self.sx * self.sx) * (self.n * self.syy - self.sy * self.sy)
        return top / np.sqrt(np.maximum(bottom, 1e-300))


def sample_ids(ids: set[int], count: int, seed: int) -> set[int]:
    return set(sorted(ids, key=lambda x: hashlib.blake2b(f"{seed}:{x}".encode(), digest_size=16).digest())[:count])


def corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64, copy=False); y = y.astype(np.float64, copy=False)
    x -= x.mean(0); y -= y.mean(0)
    return (x * y).sum(0) / np.sqrt(np.maximum(np.square(x).sum(0) * np.square(y).sum(0), 1e-300))


def ranks(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    for column in range(x.shape[1]): out[np.argsort(x[:, column]), column] = np.arange(len(x))
    return out


def group(feature: str) -> str:
    if feature.startswith("a"): return "additional"
    instrument, name = feature.split("_", 1)
    kind = "book_price_like" if name.startswith("p") else "book_volume_like" if name.startswith("v") else "trade_price_like" if name.startswith("dp") else "trade_volume_like"
    return f"{instrument}:{kind}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True); parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True); parser.add_argument("--sample-batches", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261014)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    split = json.loads(args.split.read_text(encoding="utf-8")); train = set(split["train"])
    parquet = pq.ParquetFile(args.data); seq_col = parquet.schema_arrow.names.index("seq_ix")
    index = {}
    for row_group in range(parquet.num_row_groups):
        stat = parquet.metadata.row_group(row_group).column(seq_col).statistics
        if stat is not None and stat.has_min_max:
            if stat.min != stat.max: raise ValueError("invalid row-group seq_ix stats")
            sequence_id = int(stat.min)
        else:
            values = parquet.read_row_group(row_group, columns=["seq_ix"], use_threads=False)["seq_ix"].to_numpy()
            if len(values) != 20_000 or not np.all(values == values[0]): raise ValueError("invalid row-group seq_ix values")
            sequence_id = int(values[0])
        index[sequence_id] = row_group
    chosen = sample_ids(train, args.sample_batches, args.seed)
    if len(chosen) != args.sample_batches: raise ValueError("sample exceeds train role")
    ft = {h: [[Corr(len(FEATURES)) for _ in TARGETS], []] for h in HORIZONS}
    autocorr = {lag: Corr(2) for lag in LAGS}; cross = {h: Corr(1) for h in HORIZONS}
    sampled_x, sampled_y, batch_means, stability = [], [], [], {h: [[], []] for h in HORIZONS}
    columns = ["seq_ix", "step_in_seq", "need_prediction", *FEATURES, *TARGETS]
    for seq_ix in sorted(chosen):
        table = parquet.read_row_group(index[seq_ix], columns=columns, use_threads=False)
        steps, need = table["step_in_seq"].to_numpy(), table["need_prediction"].to_numpy().astype(bool)
        if not np.array_equal(steps, np.arange(20000)) or not np.array_equal(need, steps >= WARMUP): raise ValueError(f"bad batch {seq_ix}")
        x = np.column_stack([table[name].to_numpy() for name in FEATURES]).astype(np.float32)[WARMUP:]
        y = np.column_stack([table[name].to_numpy() for name in TARGETS]).astype(np.float32)[WARMUP:]
        sampled_x.append(x[::40]); sampled_y.append(y[::40]); batch_means.append(y.mean(0))
        for lag in LAGS: autocorr[lag].add(y[:-lag], y[lag:])
        for h in HORIZONS:
            left, right = (x, y) if h == 0 else (x[:-h], y[h:])
            cross[h].add(right[:, :1], right[:, 1:2])
            for target in range(2):
                ft[h][0][target].add(left, np.repeat(right[:, target:target + 1], len(FEATURES), axis=1))
                stability[h][target].append(corr(left, np.repeat(right[:, target:target + 1], len(FEATURES), axis=1)))
    xs, ys = np.concatenate(sampled_x), np.concatenate(sampled_y)
    current = np.column_stack([ft[0][0][target].value() for target in range(2)])
    rank = np.column_stack([corr(ranks(xs), ranks(ys[:, target:target + 1])) for target in range(2)])
    top = []
    for h in HORIZONS:
        for target, name in enumerate(TARGETS):
            values = ft[h][0][target].value()
            for item in np.argsort(abs(values))[-8:][::-1]:
                seq = np.asarray(stability[h][target])[:, item]
                top.append({"horizon": h, "target": name, "feature": FEATURES[item], "pearson": float(values[item]), "batch_median": float(np.median(seq)), "batch_iqr": float(np.diff(np.percentile(seq, [25, 75]))[0]), "same_sign_fraction": float(np.mean(np.sign(seq) == np.sign(values[item])))})
    nonlinear = []
    for target, name in enumerate(TARGETS):
        for item in np.argsort(abs(current[:, target]))[-6:][::-1]:
            edges = np.quantile(xs[:, item], np.linspace(0, 1, 11)); bins = np.clip(np.searchsorted(edges, xs[:, item], side="right") - 1, 0, 9)
            nonlinear.append({"target": name, "feature": FEATURES[item], "pearson": float(current[item, target]), "spearman": float(rank[item, target]), "decile_means": [float(ys[bins == bucket, target].mean()) if np.any(bins == bucket) else None for bucket in range(10)]})
    matrix = np.corrcoef(xs, rowvar=False); grouped = {}
    for label in sorted({group(name) for name in FEATURES}): grouped[label] = [i for i, name in enumerate(FEATURES) if group(name) == label]
    group_corr = []
    for left, li in grouped.items():
        for right, ri in grouped.items():
            if left > right: continue
            values = abs(matrix[np.ix_(li, ri)])
            if left == right: values = values[~np.eye(len(li), dtype=bool)]
            group_corr.append({"left": left, "right": right, "median_abs_r": float(np.median(values)), "max_abs_r": float(values.max())})
    clipped = np.clip(ys, -2, 2); weights = abs(clipped)
    result = {"method": "deterministic 256-batch sample from fixed train role; future offsets diagnostic only", "data": {"path": str(args.data), "split": str(args.split), "role": "train", "seed": args.seed, "batches": len(chosen), "distribution_rows": len(ys)}, "target": {"quantiles": {name: [float(v) for v in np.quantile(ys[:, i], [.001, .01, .05, .5, .95, .99, .999])] for i, name in enumerate(TARGETS)}, "mean": {name: float(ys[:, i].mean()) for i, name in enumerate(TARGETS)}, "std": {name: float(ys[:, i].std()) for i, name in enumerate(TARGETS)}, "clip_fraction": {name: float(np.mean(abs(ys[:, i]) >= 2)) for i, name in enumerate(TARGETS)}, "clip_weight_fraction": {name: float(weights[abs(ys[:, i]) >= 2, i].sum() / weights[:, i].sum()) for i, name in enumerate(TARGETS)}, "autocorr": {str(lag): [float(v) for v in autocorr[lag].value()] for lag in LAGS}, "cross_target_lag": {str(h): float(cross[h].value()[0]) for h in HORIZONS}, "batch_mean_std": [float(v) for v in np.asarray(batch_means).std(0)]}, "top_feature_target": top, "nonlinear_current": nonlinear, "feature_group_dependence": group_corr, "current_pearson": {name: [{"feature": feature, "r": float(value)} for feature, value in zip(FEATURES, current[:, i], strict=True)] for i, name in enumerate(TARGETS)}}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.output / "top_feature_target.json").write_text(json.dumps(top, indent=2), encoding="utf-8")
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), constrained_layout=True)
    for i, name in enumerate(TARGETS): axes[i].hist(ys[:, i], bins=120, range=(-3, 3), density=True, color=("#1f77b4", "#c84d4d")[i]); axes[i].axvline(-2, color="black", lw=.8); axes[i].axvline(2, color="black", lw=.8); axes[i].set(title=name, xlabel="stored target", ylabel="density")
    fig.savefig(args.output / "targets.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 3.4), constrained_layout=True)
    for i, name in enumerate(TARGETS): ax.plot(LAGS, [autocorr[lag].value()[i] for lag in LAGS], marker="o", label=name)
    ax.set(xscale="symlog", xlabel="within-batch lag", ylabel="Pearson r", title="Target autocorrelation"); ax.legend(); fig.savefig(args.output / "target_autocorrelation.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for i, name in enumerate(TARGETS):
        records = [r for r in top if r["horizon"] == 0 and r["target"] == name][:8]; axes[i].barh([r["feature"] for r in records][::-1], [r["pearson"] for r in records][::-1]); axes[i].set(title=f"Current associations: {name}", xlabel="Pearson r")
    fig.savefig(args.output / "feature_target.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    for name in TARGETS:
        leader = next(r["feature"] for r in top if r["horizon"] == 0 and r["target"] == name); records = [r for r in top if r["target"] == name and r["feature"] == leader]; ax.plot([r["horizon"] for r in records], [r["pearson"] for r in records], marker="o", label=f"{name}: {leader}")
    ax.set(xlabel="diagnostic future target offset", ylabel="Pearson r", title="Leading association across offsets"); ax.legend(); fig.savefig(args.output / "future_offsets.png", dpi=160); plt.close(fig)


if __name__ == "__main__": main()
