"""Exploratory, train-fitted volatility regimes; no model fitting or core changes."""

import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import OmegaConf

OUT = Path(__file__).resolve().parent
CFG = OmegaConf.load(OUT / "config.yaml")
START = time.monotonic()
NAMES = ["low", "medium", "high"]


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False))


def progress(phase, current, total):
    status = dict(
        phase=phase,
        current=current,
        total=total,
        elapsed_seconds=round(time.monotonic() - START, 1),
    )
    save("status.json", status)
    print(json.dumps(status), flush=True)


def features(table):
    return np.column_stack([table[c].to_numpy() for c in CFG.columns]).astype(np.float64)


def volatility(x, scale, window):
    """At step t>=window use exactly window past/current one-event differences."""
    delta = np.diff(x, axis=0) / scale
    sums = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(delta, axis=0)])
    squares = np.r_[0.0, np.cumsum(np.square(delta).sum(axis=1))]
    mean = (sums[window:] - sums[:-window]) / window
    variance = (squares[window:] - squares[:-window]) / (window * x.shape[1])
    variance -= np.square(mean).mean(axis=1)
    return np.sqrt(np.maximum(variance, 0))


def preflight():
    """Check math against direct windows and prove future suffix cannot affect prefix."""
    # Arrange
    x = np.random.default_rng(42).normal(size=(91, 4)).cumsum(axis=0)
    scale = np.array([0.3, 1.0, 2.0, 4.0])
    window = 16
    # Act
    actual = volatility(x, scale, window)
    expected = np.array(
        [
            np.sqrt(np.var(np.diff(x[t - window : t + 1], axis=0) / scale, axis=0).mean())
            for t in range(window, len(x))
        ]
    )
    changed = x.copy()
    changed[60:] += 100
    # Assert
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(
        actual[: 60 - window], volatility(changed, scale, window)[: 60 - window]
    )
    np.testing.assert_allclose(volatility(np.arange(100.0)[:, None], np.ones(1), 16), 0)
    save(
        "preflight.json",
        dict(
            status="passed",
            direct_window_max_error=float(abs(actual - expected).max()),
            future_suffix_invariance=True,
            constant_drift_zero_variance=True,
        ),
    )


def train_fit():
    parquet = pq.ParquetFile(CFG.data.train)
    columns = list(CFG.columns)
    sums = np.zeros(len(columns))
    count = 0
    for i in range(parquet.num_row_groups):
        x = features(parquet.read_row_group(i, columns=columns))
        delta = np.diff(x, axis=0)
        assert np.isfinite(delta).all()
        sums += np.square(delta).sum(axis=0)
        count += len(delta)
        if i % 500 == 0:
            progress("train_scales", i, parquet.num_row_groups)
    scale = np.sqrt(sums / count)
    assert (scale > 0).all() and np.isfinite(scale).all()
    save("scales.json", dict(columns=columns, scale=scale.tolist(), differences=count))
    samples, batches = [], []
    for i in range(parquet.num_row_groups):
        table = parquet.read_row_group(i, columns=["seq_ix", *columns])
        x = features(table)
        vol = volatility(x, scale, CFG.window)
        samples.append(vol[:: CFG.threshold_stride].astype(np.float32))
        batches.append(
            dict(
                seq_ix=int(table["seq_ix"][0].as_py()),
                volatility=float(np.sqrt(np.var(np.diff(x, axis=0) / scale, axis=0).mean())),
            )
        )
        if i % 500 == 0:
            progress("train_thresholds", i, parquet.num_row_groups)
    values = np.concatenate(samples)
    thresholds = np.quantile(values, list(CFG.quantiles))
    batch_thresholds = np.quantile([r["volatility"] for r in batches], list(CFG.quantiles))
    assert thresholds[0] < thresholds[1]
    np.save(OUT / "train-volatility-sample.npy", values)
    save("train-batches.json", batches)
    fit = dict(
        scale=scale.tolist(),
        thresholds=thresholds.tolist(),
        batch_thresholds=batch_thresholds.tolist(),
        train_batches=len(batches),
        train_sample_rows=len(values),
        zero_fraction=float((values == 0).mean()),
        sample_quantiles=np.quantile(values, [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]).tolist(),
        train_group_fractions=(
            np.bincount(np.searchsorted(thresholds, values, side="right"), minlength=3)
            / len(values)
        ).tolist(),
    )
    save("fit.json", fit)
    return fit


def validation(fit):
    parquet = pq.ParquetFile(CFG.data.valid)
    ids, steps, targets, regimes, batch_regimes, volatilities = [], [], [], [], [], []
    batches = []
    all_counts = np.zeros(4, dtype=np.int64)
    for i in range(parquet.num_row_groups):
        table = parquet.read_row_group(
            i,
            columns=[
                "seq_ix",
                "step_in_seq",
                "need_prediction",
                "is_scored",
                "t0",
                "t1",
                *list(CFG.columns),
            ],
        )
        x = features(table)
        vol = volatility(x, np.asarray(fit["scale"]), CFG.window)
        groups = np.full(len(x), 3, dtype=np.int8)
        groups[CFG.window :] = np.searchsorted(fit["thresholds"], vol, side="right")
        need = table["need_prediction"].to_numpy()
        scored = need & table["is_scored"].to_numpy()
        all_counts += np.bincount(groups[need], minlength=4)
        seq = int(table["seq_ix"][0].as_py())
        bv = float(np.sqrt(np.var(np.diff(x, axis=0) / np.asarray(fit["scale"]), axis=0).mean()))
        bg = int(np.searchsorted(fit["batch_thresholds"], bv, side="right"))
        values = np.full(len(x), -1.0, dtype=np.float32)
        values[CFG.window :] = vol
        ids.append(np.full(scored.sum(), seq, dtype=np.int64))
        steps.append(table["step_in_seq"].to_numpy()[scored])
        targets.append(np.column_stack([table[c].to_numpy()[scored] for c in ["t0", "t1"]]))
        regimes.append(groups[scored])
        batch_regimes.append(np.full(scored.sum(), bg, dtype=np.int8))
        volatilities.append(values[scored])
        batches.append(
            dict(
                seq_ix=seq,
                volatility=bv,
                group=bg,
                scored_counts=np.bincount(groups[scored], minlength=4).tolist(),
            )
        )
        if i % 200 == 0:
            progress("validation_regimes", i, parquet.num_row_groups)
    save("valid-batches.json", batches)
    result = dict(
        seq_ix=np.concatenate(ids),
        steps=np.concatenate(steps),
        targets=np.concatenate(targets),
        regimes=np.concatenate(regimes),
        batch_regimes=np.concatenate(batch_regimes),
        volatility=np.concatenate(volatilities),
    )
    np.savez_compressed(OUT / "valid-regimes.npz", **result)
    save(
        "validation-distribution.json",
        dict(
            all_required_rows=all_counts.tolist(),
            batches=len(batches),
            scored_rows=len(result["seq_ix"]),
        ),
    )
    return result


def metrics(y, p):
    yc, pc = np.clip(y.astype(np.float64), -2, 2), np.clip(p.astype(np.float64), -2, 2)
    w = abs(yc)
    sw = w.sum(axis=0)
    ym, pm = (w * yc).sum(axis=0) / sw, (w * pc).sum(axis=0) / sw
    cov = (w * (yc - ym) * (pc - pm)).sum(axis=0)
    denominator = np.sqrt((w * (yc - ym) ** 2).sum(axis=0) * (w * (pc - pm) ** 2).sum(axis=0))
    wp = cov / denominator
    return dict(
        wp=float(wp.mean()),
        wp_targets=wp.tolist(),
        mse=float(np.mean((p.astype(np.float64) - y) ** 2)),
        clipped_mse=float(np.mean((pc - yc) ** 2)),
        target_rms=np.sqrt(np.mean(yc**2, axis=0)).tolist(),
        prediction_rms=np.sqrt(np.mean(pc**2, axis=0)).tolist(),
        weight=sw.tolist(),
    )


def evaluate(data):
    results = []
    reference = Path(CFG.reference)
    for variant in CFG.variants:
        for seed in CFG.seeds:
            directory = reference / variant / f"seed-{seed}"
            z = np.load(directory / "verification-predictions.npz")
            chosen = np.isin(data["seq_ix"], np.unique(z["seq_ix"]))
            ids, y = data["seq_ix"][chosen], data["targets"][chosen]
            np.testing.assert_array_equal(ids, z["seq_ix"])
            np.testing.assert_array_equal(y, z["targets"])
            result = json.loads((directory / "result.json").read_text())
            raw = z["predictions"]
            cal = raw * np.array(result["calibration"]["a"], dtype=np.float32)
            cal += np.array(result["calibration"]["b"], dtype=np.float32)
            for kind, p in [("raw", raw), ("calibrated", cal)]:
                total = metrics(y, p)
                assert abs(total["wp"] - result[kind]["weighted_pearson"]) < 1e-10
                for mode in ["regimes", "batch_regimes"]:
                    group_ids = data[mode][chosen]
                    for group in range(4 if mode == "regimes" else 3):
                        mask = group_ids == group
                        results.append(
                            dict(
                                variant=variant,
                                seed=int(seed),
                                kind=kind,
                                mode=mode,
                                group=group,
                                rows=int(mask.sum()),
                                batches=int(len(np.unique(ids[mask]))),
                                **metrics(y[mask], p[mask]),
                            )
                        )
            progress(
                "score_cached_predictions", len(results), len(CFG.variants) * len(CFG.seeds) * 14
            )
    save("scores.json", results)
    return results


def report(fit, data, results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines = [
        "# Волатильность: исследовательское разделение данных",
        "",
        "Статус: все данные обработаны, соответствие кэшированных предсказаний проверено.",
        "",
        "Показатель — корень среднего по 22 i0_p* дисперсий однособытийных изменений "
        "за последние 256 событий. "
        "Каждая разность делится на RMS разностей своего столбца на всём train. ddof=0. "
        "Это подвижность анонимных признаков, не процентная волатильность исходной цены.",
        "",
        f"Train: {fit['train_batches']} батчей. Пороги: {fit['thresholds']}. "
        f"Пороги — терцили {fit['train_sample_rows']} окон (каждое 32-е окно каждого батча). "
        "Первые 256 строк батча — отдельная группа прогрева; "
        "на первой доступной оценке используются изменения 1..256.",
        "",
        "## Проверка GRU, 937 verification-батчей",
        "",
        "Пороги зафиксированы на train. Таргеты не участвуют в построении групп. "
        "Оценка проводится по прежним verification-предсказаниям, "
        "без нового выбора эпох, обучения или подбора калибровки.",
        "",
        "| Режим | Строк | Батчей с режимом | WP ± SD, GRU accum4 | "
        "WP с калибровкой | MSE | RMS таргета t0/t1 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    summary = []
    for group in range(4):
        rr = [
            r
            for r in results
            if r["variant"] == "chunk256_accum4"
            and r["kind"] == "raw"
            and r["mode"] == "regimes"
            and r["group"] == group
        ]
        cr = [
            r
            for r in results
            if r["variant"] == "chunk256_accum4"
            and r["kind"] == "calibrated"
            and r["mode"] == "regimes"
            and r["group"] == group
        ]
        row = dict(
            group=group,
            name=([*NAMES, "warmup"])[group],
            rows=rr[0]["rows"],
            batches=rr[0]["batches"],
            wp_mean=float(np.mean([r["wp"] for r in rr])),
            wp_sd=float(np.std([r["wp"] for r in rr], ddof=1)),
            calibrated_wp=float(np.mean([r["wp"] for r in cr])),
            mse=float(np.mean([r["mse"] for r in rr])),
            target_rms=rr[0]["target_rms"],
        )
        summary.append(row)
        lines.append(
            f"| {row['name']} | {row['rows']} | {row['batches']} | "
            f"{row['wp_mean']:.6f} ± {row['wp_sd']:.6f} | {row['calibrated_wp']:.6f} | "
            f"{row['mse']:.6f} | {row['target_rms'][0]:.4f} / {row['target_rms'][1]:.4f} |"
        )
    lines += [
        "",
        "## Сравнение рецептов по режимам",
        "",
        "| Режим | Baseline WP | Clip target WP | Accum4 WP |",
        "|---|---:|---:|---:|",
    ]
    for group in range(3):
        means = [
            np.mean(
                [
                    r["wp"]
                    for r in results
                    if r["variant"] == variant
                    and r["mode"] == "regimes"
                    and r["kind"] == "raw"
                    and r["group"] == group
                ]
            )
            for variant in CFG.variants
        ]
        lines.append(f"| {NAMES[group]} | " + " | ".join(f"{v:.6f}" for v in means) + " |")
    lines += [
        "",
        "## Ограничения и интерпретация",
        "",
        "Группы динамические: один батч может попадать во все три. "
        "Батчи нельзя складывать по количеству присутствия режимов. "
        "WP считается глобально внутри группы по каждой цели, затем усредняется; "
        "среднее групповых WP не равно общему WP. "
        "SD — разброс трёх seed, не доверительный интервал. "
        "Ранее использовавшийся validation не является новым скрытым тестом. "
        "MSE считается по исходным таргетам и предсказаниям; "
        "дополнительно в scores.json сохранён clipped MSE.",
        "",
        "Группировка целых батчей в scores.json (batch_regimes) использует весь батч "
        "и годится только для описательного анализа. "
        "Группировка окон причинная. Масштабы и пороги зависят только от train. "
        "Окно 256 и три группы выбраны заранее; альтернативные окна не подбирались по validation. "
        "Отдельные модели по режимам не обучались; преимущество такой специализации не доказано.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    save("summary.json", summary)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sample = np.load(OUT / "train-volatility-sample.npy")
    valid = data["volatility"][data["regimes"] != 3]
    bins = np.linspace(-3, 1.5, 100)
    axes[0].hist(
        np.log10(np.maximum(sample, 1e-8)),
        bins=bins,
        density=True,
        histtype="step",
        label=f"train, zero={np.mean(sample == 0):.1%}",
    )
    axes[0].hist(
        np.log10(np.maximum(valid, 1e-8)),
        bins=bins,
        density=True,
        histtype="step",
        label=f"valid scored, zero={np.mean(valid == 0):.1%}",
    )
    for threshold in fit["thresholds"]:
        axes[0].axvline(np.log10(threshold), color="grey", linestyle="--")
    axes[0].set(xlabel="log10(volatility proxy), positive part", ylabel="Density")
    axes[0].legend()
    for variant in CFG.variants:
        means, stds = [], []
        for group in range(3):
            values = [
                r["wp"]
                for r in results
                if r["variant"] == variant
                and r["mode"] == "regimes"
                and r["kind"] == "raw"
                and r["group"] == group
            ]
            means.append(np.mean(values))
            stds.append(np.std(values, ddof=1))
        axes[1].errorbar(NAMES, means, yerr=stds, marker="o", capsize=3, label=variant)
    axes[1].set(xlabel="Volatility regime", ylabel="WP (mean ± seed SD)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "regimes.png", dpi=160)
    plt.close(fig)


def main():
    pa.set_cpu_count(CFG.arrow_threads)
    preflight()
    fit = (
        train_fit()
        if not (OUT / "fit.json").exists()
        else json.loads((OUT / "fit.json").read_text())
    )
    if (OUT / "valid-regimes.npz").exists():
        data = dict(np.load(OUT / "valid-regimes.npz"))
    else:
        data = validation(fit)
    results = evaluate(data)
    report(fit, data, results)
    progress("completed", 1, 1)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        save("status.json", dict(phase="failed", error=repr(error)))
        raise
