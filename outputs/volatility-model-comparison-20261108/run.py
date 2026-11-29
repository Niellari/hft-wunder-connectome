"""Frozen volatility groups: compare saved DeepLOB, XGBoost and GRU models."""

import argparse
import importlib.util
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from omegaconf import OmegaConf

from hft.data import SequenceDataset
from hft.models import load_model

OUT = Path(__file__).resolve().parent
CFG = OmegaConf.load(OUT / "config.yaml")
START = time.monotonic()
WORKER_MODELS = None
WORKER_DATA = None


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False))


def progress(phase, current, total):
    state = dict(
        phase=phase,
        current=current,
        total=total,
        elapsed_seconds=round(time.monotonic() - START, 1),
    )
    save("status.json", state)
    print(json.dumps(state), flush=True)


def grouped(model, batches):
    net = model.network
    x = torch.from_numpy(np.stack([b.features for b in batches])).to("cuda")
    state = net.initial_state(len(batches))
    predictions = torch.empty((len(batches), 20000, 2), device="cuda")
    with torch.inference_mode():
        for start in range(0, 20000, CFG.chunk_length):
            stop = min(start + CFG.chunk_length, 20000)
            values, state = net(x[:, start:stop], state)
            predictions[:, start:stop] = values
    values = predictions.cpu().numpy()
    assert np.isfinite(values).all()
    return values


def run_deeplob(name, artifact, data):
    path = OUT / f"{name}.npz"
    if path.exists():
        return
    model = load_model(Path(artifact))
    model.network.to("cuda").eval()
    iterator = iter(data)
    predictions, targets, ids = [], [], []
    count = 0
    while batches := tuple(islice(iterator, CFG.group_size)):
        values = grouped(model, batches)
        if count == 0:
            reference = next(model.predict([batches[0]])).predictions
            error = float(np.max(abs(reference - values[0])))
            np.testing.assert_allclose(values[0], reference, rtol=1e-4, atol=1e-5)
            save(
                f"{name}-preflight.json",
                dict(grouped_matches_standard=True, max_error=error, artifact=str(artifact)),
            )
        for batch, p in zip(batches, values, strict=True):
            mask = batch.need_prediction & batch.is_scored
            predictions.append(p[mask])
            targets.append(batch.targets[mask])
            ids.append(np.full(mask.sum(), batch.seq_ix, dtype=np.int64))
        count += len(batches)
        if count % 32 == 0:
            progress(name, count, len(data.sequence_ids))
    np.savez_compressed(
        path,
        predictions=np.concatenate(predictions),
        targets=np.concatenate(targets),
        seq_ix=np.concatenate(ids),
    )
    del model
    torch.cuda.empty_cache()


def worker_setup():
    global WORKER_MODELS, WORKER_DATA
    torch.set_num_threads(1)
    pa.set_cpu_count(1)
    WORKER_MODELS = {
        name: load_model(Path(path)) for name, path in CFG.models.items() if name.startswith("xgb")
    }
    for model in WORKER_MODELS.values():
        model.booster.set_param({"device": "cpu", "nthread": 1})
    WORKER_DATA = SequenceDataset(Path(CFG.valid))


def worker_one(seq):
    cache = OUT / "tree-batches" / f"{seq}.npz"
    if cache.exists():
        return seq
    batch = next(iter(WORKER_DATA.select([seq])))
    mask = batch.need_prediction & batch.is_scored
    outputs = dict(targets=batch.targets[mask])
    for name, model in WORKER_MODELS.items():
        state = model.create_feature_state()
        x = state.transform(batch.features)
        p = model.booster.inplace_predict(x, iteration_range=(0, model.best_round))
        assert p.shape == (20000, 2) and np.isfinite(p).all()
        outputs[name] = p[mask]
        if seq == WORKER_DATA.sequence_ids[0]:
            # First batch may not belong to verification; main also checks first selected batch.
            assert np.isfinite(outputs[name]).all()
    np.savez_compressed(cache, **outputs)
    return seq


def tree_preflight(data):
    batch = next(iter(data))
    checks = {}
    for name, artifact in CFG.models.items():
        if not name.startswith("xgb"):
            continue
        model = load_model(Path(artifact))
        model.booster.set_param({"device": "cpu", "nthread": 1})
        state = model.create_feature_state()
        x = state.transform(batch.features[:512])
        predictor = model.create_predictor()
        step_features = np.stack([predictor.state.update(row) for row in batch.features[:512]])
        np.testing.assert_allclose(x, step_features, rtol=1e-6, atol=1e-6)
        p = model.booster.inplace_predict(x, iteration_range=(0, model.best_round))
        q = predictor.booster.inplace_predict(step_features, iteration_range=(0, model.best_round))
        np.testing.assert_allclose(p, q, rtol=1e-5, atol=1e-6)
        checks[name] = dict(
            features_max_error=float(abs(x - step_features).max()),
            predictions_max_error=float(abs(p - q).max()),
        )
    save("tree-preflight.json", checks)


def scores():
    spec = importlib.util.spec_from_file_location(
        "regime_analysis", OUT.parent / "volatility-regimes-20261108/run.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = np.load(CFG.regimes)
    reference = np.load(
        Path(CFG.gru_reference) / "chunk256_accum4/seed-42/verification-predictions.npz"
    )
    selected = np.isin(data["seq_ix"], np.unique(reference["seq_ix"]))
    ids, y, groups = data["seq_ix"][selected], data["targets"][selected], data["regimes"][selected]
    np.testing.assert_array_equal(ids, reference["seq_ix"])
    outputs = {}
    for name in CFG.models:
        if name.startswith("deeplob"):
            z = np.load(OUT / f"{name}.npz")
            np.testing.assert_array_equal(z["seq_ix"], ids)
            np.testing.assert_array_equal(z["targets"], y)
            outputs[name] = [z["predictions"]]
        else:
            parts, targets = [], []
            for seq in np.unique(ids):
                z = np.load(OUT / "tree-batches" / f"{seq}.npz")
                parts.append(z[name])
                targets.append(z["targets"])
            np.testing.assert_array_equal(np.concatenate(targets), y)
            outputs[name] = [np.concatenate(parts)]
    for variant in ["clipped_target", "chunk256_accum4"]:
        outputs[f"gru_{variant}"] = []
        for seed in [42, 43, 44]:
            z = np.load(
                Path(CFG.gru_reference) / variant / f"seed-{seed}/verification-predictions.npz"
            )
            np.testing.assert_array_equal(z["seq_ix"], ids)
            np.testing.assert_array_equal(z["targets"], y)
            outputs[f"gru_{variant}"].append(z["predictions"])
    rows = []
    for name, seeds in outputs.items():
        for group in [-1, 0, 1, 2, 3]:
            mask = np.ones(len(y), bool) if group == -1 else groups == group
            yy = y[mask]
            values = []
            for p in seeds:
                pp = p[mask]
                metrics = module.metrics(yy, pp)
                weights = abs(np.clip(yy.astype(np.float64), -2, 2))
                metrics["weighted_mse"] = float(
                    (weights * (pp.astype(np.float64) - yy) ** 2).sum() / weights.sum()
                )
                values.append(metrics)
            rows.append(
                dict(
                    model=name,
                    group=group,
                    rows=int(mask.sum()),
                    seeds=len(seeds),
                    wp=float(np.mean([v["wp"] for v in values])),
                    mse=float(np.mean([v["mse"] for v in values])),
                    weighted_mse=float(np.mean([v["weighted_mse"] for v in values])),
                    clipped_mse=float(np.mean([v["clipped_mse"] for v in values])),
                    per_seed=values,
                )
            )
    save("scores.json", rows)
    names = {0: "Низкая", 1: "Средняя", 2: "Высокая", 3: "Прогрев", -1: "Все строки"}
    lines = [
        "# DeepLOB, XGBoost и GRU по группам подвижности",
        "",
        "937 verification-батчей, 1 781 904 scored-строки; "
        "одинаковые строки, маски и train-пороги. "
        "Готовые модели, без нового обучения и калибровки. "
        "GRU — среднее трёх seed, остальные — один артефакт.",
        "",
    ]
    for group in [-1, 0, 1, 2, 3]:
        lines += [
            f"## {names[group]}",
            "",
            "| Модель | WP | MSE | Weighted MSE | Clipped MSE |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in sorted([r for r in rows if r["group"] == group], key=lambda r: -r["wp"]):
            lines.append(
                f"| {row['model']} | {row['wp']:.6f} | {row['mse']:.6f} | "
                f"{row['weighted_mse']:.6f} | {row['clipped_mse']:.6f} |"
            )
        lines.append("")
    lines += [
        "## Ограничения",
        "",
        "Weighted MSE = sum(abs(clip(y,-2,2)) * (prediction-y)^2) / sum(abs(clip(y,-2,2))). "
        "Clipped MSE клипует и y, и prediction в [-2,2]. MSE использует исходные значения. "
        "Значения loss разных формул нельзя напрямую сравнивать между собой.",
        "",
        "Это сравнение имеющихся обученных моделей, а не контролируемое сравнение архитектур: "
        "объём обучения, число эпох и training loss различаются. "
        "DeepLOB выбирался ранее по полному "
        "validation, поэтому verification не является независимым от выбора этих моделей. "
        "Проверка исследовательская; выигрыш на скрытом тесте "
        "и пользу переключения моделей она не доказывает.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["all", "deeplob", "trees"], nargs="?", default="all")
    phase = parser.parse_args().phase
    progress("starting_" + phase, 0, 937)
    torch.set_num_threads(CFG.torch_threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pa.set_cpu_count(2)
    reference = np.load(
        Path(CFG.gru_reference) / "chunk256_accum4/seed-42/verification-predictions.npz"
    )
    data = SequenceDataset(Path(CFG.valid)).select(np.unique(reference["seq_ix"]).tolist())
    assert len(data.sequence_ids) == 937
    if phase in {"all", "deeplob"}:
        for name, artifact in CFG.models.items():
            if name.startswith("deeplob"):
                run_deeplob(name, artifact, data)
    if phase == "deeplob":
        progress("deeplob_completed", 937, 937)
        return
    tree_preflight(data)
    (OUT / "tree-batches").mkdir(exist_ok=True)
    with ProcessPoolExecutor(
        max_workers=CFG.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=worker_setup,
    ) as pool:
        for count, _ in enumerate(pool.map(worker_one, data.sequence_ids, chunksize=1), 1):
            if count % 16 == 0:
                progress("xgboost", count, 937)
    scores()
    progress("completed", 1, 1)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        save("status.json", dict(phase="failed", error=repr(error)))
        raise
