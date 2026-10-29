"""Historical MICRO 4 runner: F2 with train-only PCA, events or directional change.

This preserves the local `hft-micro4-v1` protocol. It is not a submission
runner and does not access official validation or protected holdout. Mode C is
preserved only to reproduce an invalid historical artifact: its threshold
observes future rows within a sequence.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil
import pyarrow.parquet as pq

WARMUP, LENGTH, SEED = 99, 20_000, 42
PRICE = np.r_[np.arange(0, 22), np.arange(52, 74)]
OTHER = np.setdiff1d(np.arange(112), PRICE)
GROUPS = (np.arange(0, 22), np.arange(22, 44), np.arange(52, 74), np.arange(74, 96))


def dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=lambda x: x.item()), encoding="utf-8"
    )


def delta(x: np.ndarray, lag: int) -> np.ndarray:
    result = np.zeros_like(x, dtype=np.float32)
    result[lag:] = x[lag:] - x[:-lag]
    return result


def ema_delta(x: np.ndarray, span: int) -> np.ndarray:
    alpha = np.float32(2 / (span + 1))
    result = np.empty_like(x, dtype=np.float32)
    state = np.zeros(x.shape[1], dtype=np.float32)
    for row_ix, row in enumerate(delta(x, 1)):
        state = alpha * row + (1 - alpha) * state
        result[row_ix] = state
    return result


def f2(raw: np.ndarray) -> np.ndarray:
    price, other = raw[:, PRICE], raw[:, OTHER]
    return np.column_stack(
        (
            raw,
            *(delta(price, lag) for lag in (1, 4, 16, 64)),
            *(ema_delta(price, span) for span in (4, 16, 64)),
            *(delta(other, lag) for lag in (4, 16)),
            *(ema_delta(other, span) for span in (4, 16)),
        )
    ).astype(np.float32)


@dataclass
class State:
    means: list[np.ndarray]
    components: list[np.ndarray]
    event_scale: np.ndarray

    def serializable(self) -> dict[str, object]:
        return {
            "means": [x.tolist() for x in self.means],
            "components": [x.tolist() for x in self.components],
            "event_scale": self.event_scale.tolist(),
        }


def fit_state(rows: list[np.ndarray]) -> State:
    sample = np.concatenate(rows)
    means, components = [], []
    for group in GROUPS:
        values = sample[:, group].astype(np.float64)
        mean = values.mean(0)
        _, _, right = np.linalg.svd(values - mean, full_matrices=False)
        means.append(mean.astype(np.float32))
        components.append(right[:4].astype(np.float32))
    changes = np.abs(np.diff(sample, axis=0))
    scale = np.maximum(np.quantile(changes, 0.90, axis=0), 1e-6).astype(np.float32)
    return State(means, components, scale)


def pca_features(raw: np.ndarray, state: State) -> np.ndarray:
    return np.column_stack(
        [
            (raw[:, group] - mean) @ component.T
            for group, mean, component in zip(GROUPS, state.means, state.components)
        ]
    ).astype(np.float32)


def event_features(raw: np.ndarray, state: State) -> np.ndarray:
    absolute_delta = np.abs(delta(raw, 1))
    changed = absolute_delta > state.event_scale
    groups = []
    for group in GROUPS:
        event = changed[:, group].mean(1)
        magnitude = absolute_delta[:, group].mean(1)
        signed = delta(raw[:, group], 1).mean(1)
        age = np.zeros(len(raw), dtype=np.float32)
        run = np.zeros(len(raw), dtype=np.float32)
        count = np.zeros(len(raw), dtype=np.float32)
        decayed_count = 0.0
        for row_ix, hit in enumerate(event > 0.25):
            age[row_ix] = 0 if hit else (age[row_ix - 1] + 1 if row_ix else 0)
            run[row_ix] = run[row_ix - 1] + 1 if hit and row_ix else float(hit)
            decayed_count = 0.95 * decayed_count + float(hit)
            count[row_ix] = decayed_count
        groups.append(
            np.column_stack(
                (age, run, count, magnitude, signed, ema_delta(signed[:, None], 32)[:, 0])
            )
        )
    return np.column_stack(groups).astype(np.float32)


def directional_change(raw: np.ndarray) -> np.ndarray:
    """Historical non-causal variant retained only to reproduce invalid C artifacts.

    Its threshold is fitted on an entire sequence, so it observes future rows.
    Do not use mode C for a causal experiment or compare its score with A/B.
    """
    values = np.column_stack([np.median(raw[:, group], axis=1) for group in GROUPS[:2]])
    pieces = []
    for col_ix in range(values.shape[1]):
        phase, extreme, age = 0.0, float(values[0, col_ix]), 0.0
        rows = np.zeros((len(values), 5), dtype=np.float32)
        threshold = max(
            float(np.quantile(np.abs(delta(values[:, col_ix : col_ix + 1], 1)), 0.75)), 1e-6
        )
        history: list[tuple[float, float]] = []
        for row_ix, value in enumerate(values[:, col_ix]):
            if phase >= 0:
                extreme = max(extreme, float(value))
                if extreme - value >= threshold:
                    history.append((extreme, age))
                    phase, extreme, age = -1.0, float(value), 0.0
            else:
                extreme = min(extreme, float(value))
                if value - extreme >= threshold:
                    history.append((extreme, age))
                    phase, extreme, age = 1.0, float(value), 0.0
            age += 1.0
            recent = history[-3:]
            rows[row_ix] = (
                phase,
                age / 256.0,
                value - extreme,
                recent[-1][1] / 256.0 if recent else 0.0,
                len(recent) / 3.0,
            )
        pieces.append(rows)
    return np.column_stack(pieces)


def features(raw: np.ndarray, mode: str, state: State) -> np.ndarray:
    base, pcs = f2(raw), pca_features(raw, state)
    if mode == "A":
        return np.column_stack((base, pcs))
    if mode == "B":
        return np.column_stack((base, pcs, event_features(raw, state)))
    if mode == "C":
        return np.column_stack((base, pcs, directional_change(raw)))
    raise ValueError(mode)


def read_columns(parquet: pq.ParquetFile) -> tuple[list[str], list[str]]:
    names = parquet.schema.names
    return [name for name in names if name.startswith(("i0_", "i1_", "a"))], [
        name for name in ("t0", "t1") if name in names
    ]


def read_sequence(
    parquet: pq.ParquetFile, row_group: int, columns: list[str], targets: list[str]
) -> tuple[int, np.ndarray, np.ndarray]:
    table = parquet.read_row_group(
        row_group,
        columns=["seq_ix", "step_in_seq", "need_prediction", *columns, *targets],
        use_threads=False,
    )
    steps = table["step_in_seq"].to_numpy()
    need = table["need_prediction"].to_numpy().astype(bool)
    if (
        len(steps) != LENGTH
        or not np.array_equal(steps, np.arange(LENGTH))
        or not np.array_equal(need, steps >= WARMUP)
    ):
        raise ValueError("sequence contract")
    return (
        int(table["seq_ix"][0].as_py()),
        np.column_stack([table[name].to_numpy() for name in columns]).astype("f4"),
        np.column_stack([table[name].to_numpy() for name in targets]).astype("f4"),
    )


def score(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    values = []
    for target_ix in range(2):
        actual = np.clip(targets[:, target_ix], -2, 2).astype("f8")
        predicted = np.clip(predictions[:, target_ix], -2, 2).astype("f8")
        weights = np.abs(actual)
        actual_mean = (weights * actual).sum() / weights.sum()
        predicted_mean = (weights * predicted).sum() / weights.sum()
        value = (weights * (actual - actual_mean) * (predicted - predicted_mean)).sum()
        denominator = np.sqrt(
            (weights * (actual - actual_mean) ** 2).sum()
            * (weights * (predicted - predicted_mean) ** 2).sum()
        )
        values.append(float(value / denominator))
    return {"t0": values[0], "t1": values[1], "global_wp": float(np.mean(values))}


def sampled_steps(rows_per_sequence: int) -> np.ndarray:
    base = np.linspace(WARMUP, LENGTH - 1, 4096, dtype=np.int32)
    if rows_per_sequence == 4096:
        return base
    if rows_per_sequence == 1024:
        return base[::4]
    if rows_per_sequence == 250:
        return np.linspace(WARMUP, LENGTH - 1, 250, dtype=np.int32)
    raise ValueError("only 250, 1024, or 4096 rows per sequence are supported")


def manifest(
    parquet: pq.ParquetFile, output: Path, rows_per_sequence: int, pca_sequences: int, pca_rows: int
) -> dict[str, object]:
    ids = [
        int(parquet.read_row_group(ix, columns=["seq_ix"])["seq_ix"][0].as_py())
        for ix in range(parquet.num_row_groups)
    ]
    shuffled = np.random.default_rng(SEED).permutation(ids).tolist()
    value = {
        "protocol": "hft-micro4-v1",
        "seed": SEED,
        "train_sequences": [int(x) for x in shuffled[32:544]],
        "selection_sequences": [int(x) for x in shuffled[:32]],
        "train_rows_per_sequence": rows_per_sequence,
        "pca_train_sequences": [int(x) for x in shuffled[32 : 32 + pca_sequences]],
        "pca_rows_per_sequence": pca_rows,
        "protected_holdout_read": False,
        "official_validation_read": False,
    }
    dump(output / "manifest.json", value)
    return value


def evaluate(
    parquet: pq.ParquetFile,
    lookup: dict[int, int],
    value: dict[str, object],
    mode: str,
    state: State,
    columns: list[str],
    targets: list[str],
    predict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    actual, predicted, sequence_ids = [], [], []
    for sequence in value["selection_sequences"]:
        sequence_id, raw, y = read_sequence(parquet, lookup[int(sequence)], columns, targets)
        x = features(raw, mode, state)[WARMUP:]
        actual.append(y[WARMUP:])
        predicted.append(predict(x))
        sequence_ids.append(np.full(len(x), sequence_id, dtype=np.int32))
    return np.concatenate(actual), np.concatenate(predicted), np.concatenate(sequence_ids)


def run_xgboost(x: np.ndarray, y: np.ndarray, prefixes: list[int], output: Path):
    import xgboost as xgb

    matrix = xgb.QuantileDMatrix(x, label=y)
    parameters = {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "device": "cpu",
        "multi_strategy": "multi_output_tree",
        "max_depth": 6,
        "eta": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "max_bin": 256,
        "nthread": 2,
        "seed": SEED,
    }
    elapsed: dict[str, float] = {}
    started = time.perf_counter()

    class Checkpoint(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            trees = epoch + 1
            if trees in prefixes:
                elapsed[str(trees)] = time.perf_counter() - started
                model.save_model(output / f"checkpoint_{trees}.json")
            return False

    model = xgb.train(parameters, matrix, num_boost_round=max(prefixes), callbacks=[Checkpoint()])
    return model, parameters, elapsed


def run_mlp(x: np.ndarray, y: np.ndarray):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean, std = x.mean(0), np.maximum(x.std(0), 1e-5)
    width = x.shape[1]
    network = torch.nn.Sequential(
        torch.nn.Linear(width, 256),
        torch.nn.GELU(),
        torch.nn.LayerNorm(256),
        torch.nn.Linear(256, 128),
        torch.nn.GELU(),
        torch.nn.Linear(128, 2),
    ).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3, weight_decay=1e-4)
    random = np.random.default_rng(SEED)
    for _ in range(8):
        for indices in random.permutation(len(x)).reshape(-1, 1024):
            values = torch.from_numpy(((x[indices] - mean) / std).astype("f4")).to(device)
            target = torch.from_numpy(y[indices]).to(device)
            optimizer.zero_grad()
            torch.nn.functional.mse_loss(network(values), target).backward()
            optimizer.step()

    def predict(values: np.ndarray) -> np.ndarray:
        network.eval()
        with torch.no_grad():
            return np.concatenate(
                [
                    network(
                        torch.from_numpy(((values[ix : ix + 8192] - mean) / std).astype("f4")).to(
                            device
                        )
                    )
                    .cpu()
                    .numpy()
                    for ix in range(0, len(values), 8192)
                ]
            ).astype("f4")

    return network, predict, {"device": str(device), "epochs": 8, "mean": mean, "std": std}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("xgb", "mlp"), required=True)
    parser.add_argument("--mode", choices=("A", "B", "C"), required=True)
    parser.add_argument("--train-rows-per-sequence", type=int, default=250)
    parser.add_argument("--pca-sequences", type=int, default=64)
    parser.add_argument("--pca-rows-per-sequence", type=int, default=256)
    parser.add_argument("--tree-prefixes", default="32,64,128,256")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    parquet = pq.ParquetFile(args.data)
    columns, targets = read_columns(parquet)
    value = manifest(
        parquet,
        args.output,
        args.train_rows_per_sequence,
        args.pca_sequences,
        args.pca_rows_per_sequence,
    )
    lookup = {
        int(parquet.read_row_group(ix, columns=["seq_ix"])["seq_ix"][0].as_py()): ix
        for ix in range(parquet.num_row_groups)
    }
    pca_rows = [
        read_sequence(parquet, lookup[seq], columns, targets)[1][
            np.linspace(WARMUP, LENGTH - 1, args.pca_rows_per_sequence, dtype=np.int32)
        ]
        for seq in value["pca_train_sequences"]
    ]
    state = fit_state(pca_rows)
    dump(args.output / "pca_parameters.json", state.serializable())
    steps = sampled_steps(args.train_rows_per_sequence)
    samples, labels = [], []
    for seq in value["train_sequences"]:
        _, raw, target = read_sequence(parquet, lookup[seq], columns, targets)
        samples.append(features(raw, args.mode, state)[steps])
        labels.append(target[steps])
    x, y = np.concatenate(samples), np.concatenate(labels)
    dump(
        args.output / "resource_preflight.json",
        {
            "available_ram": psutil.virtual_memory().available,
            "x_bytes": x.nbytes,
            "y_bytes": y.nbytes,
            "feature_count": x.shape[1],
        },
    )
    started = time.perf_counter()
    if args.backend == "xgb":
        prefixes = [int(item) for item in args.tree_prefixes.split(",")]
        if not prefixes or sorted(set(prefixes)) != prefixes:
            raise ValueError("tree prefixes must be strictly increasing")
        model, parameters, elapsed = run_xgboost(x, y, prefixes, args.output)
        result: dict[str, object] = {"backend": "xgboost", "parameters": parameters, "prefixes": {}}
        for trees in prefixes:
            yy, pp, seq = evaluate(
                parquet,
                lookup,
                value,
                args.mode,
                state,
                columns,
                targets,
                lambda values, trees=trees: model.inplace_predict(
                    values, iteration_range=(0, trees)
                ),
            )
            result["prefixes"][str(trees)] = {
                **score(yy, pp),
                "train_seconds_to_prefix": elapsed[str(trees)],
            }
            np.savez_compressed(
                args.output / f"predictions_{trees}.npz", seq_ix=seq, targets=yy, predictions=pp
            )
        model.save_model(args.output / "model.json")
    else:
        model, predict, details = run_mlp(x, y)
        yy, pp, seq = evaluate(parquet, lookup, value, args.mode, state, columns, targets, predict)
        import torch

        torch.save({"state_dict": model.state_dict(), **details}, args.output / "model.pt")
        result = {
            "backend": "mlp",
            "details": {key: item for key, item in details.items() if key not in ("mean", "std")},
            "metrics": score(yy, pp),
        }
        np.savez_compressed(args.output / "predictions.npz", seq_ix=seq, targets=yy, predictions=pp)
    result.update(
        {
            "mode": args.mode,
            "seconds": time.perf_counter() - started,
            "rows": len(x),
            "features": x.shape[1],
        }
    )
    dump(args.output / "metrics.json", result)
    print(json.dumps(result, default=lambda item: item.item()))


if __name__ == "__main__":
    main()
