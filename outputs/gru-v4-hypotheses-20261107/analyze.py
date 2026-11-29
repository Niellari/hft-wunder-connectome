"""Independently score all seeds and compare each hypothesis with its control."""

import csv
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

OUT = Path(__file__).resolve().parent


def moments(y, p, starts):
    y, p = np.clip(y.astype(np.float64), -2, 2), np.clip(p.astype(np.float64), -2, 2)
    w = np.abs(y)
    return np.stack(
        [
            np.add.reduceat(v, starts, axis=0)
            for v in (w, w * y, w * p, w * y * y, w * p * p, w * y * p)
        ],
        axis=1,
    )


def score(stats):
    w, sy, sp, syy, spp, syp = np.moveaxis(stats, -2, 0)
    denominator = np.sqrt(np.maximum(syy - sy * sy / w, 0) * np.maximum(spp - sp * sp / w, 0))
    return np.clip((syp - sy * sp / w) / denominator, -1, 1).mean(axis=-1)


def main():
    cfg = OmegaConf.load(OUT / "config.yaml")
    results = json.loads((OUT / "results.json").read_text())["runs"]
    assert len(results) == len(cfg.variants) * len(cfg.seeds)
    indexed = {(r["variant"], r["seed"]): r for r in results}
    for seed in cfg.seeds:
        assert len({indexed[name, seed]["initial_weights_sha256"] for name in cfg.variants}) == 1
    fingerprints = {indexed["baseline", seed]["initial_weights_sha256"] for seed in cfg.seeds}
    assert len(fingerprints) == len(cfg.seeds)
    reference_ids = reference_y = None
    cached, errors = {}, []
    for result in results:
        assert result["train_batches_per_epoch"] == 10607
        assert (
            1 <= result["best_epoch"] <= result["completed_epochs"] <= cfg.selection.maximum_epochs
        )
        path = OUT / result["variant"] / f"seed-{result['seed']}"
        prediction_file = np.load(path / "verification-predictions.npz")
        ids, y, raw = (prediction_file[k] for k in ("seq_ix", "targets", "predictions"))
        if reference_ids is None:
            reference_ids, reference_y = ids.copy(), y.copy()
        else:
            np.testing.assert_array_equal(ids, reference_ids)
            np.testing.assert_array_equal(y, reference_y)
        starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        assert len(starts) == 937 and len(ids) == 1781904
        adjusted = raw * np.asarray(result["calibration"]["a"], np.float32)
        adjusted = adjusted + np.asarray(result["calibration"]["b"], np.float32)
        for kind, predictions in (("raw", raw), ("calibrated", adjusted)):
            batch_stats = moments(y, predictions, starts)
            independent = float(score(batch_stats.sum(axis=0)))
            error = abs(independent - result[kind]["weighted_pearson"])
            assert error < 1e-10, (result["variant"], result["seed"], error)
            errors.append(error)
            cached[result["variant"], result["seed"], kind] = batch_stats
    summaries = []
    for name in cfg.variants:
        runs = [indexed[name, seed] for seed in cfg.seeds]
        summaries.append(
            dict(
                variant=name,
                raw_mean=float(np.mean([r["raw"]["weighted_pearson"] for r in runs])),
                raw_std=float(np.std([r["raw"]["weighted_pearson"] for r in runs], ddof=1)),
                calibrated_mean=float(np.mean([r["calibrated"]["weighted_pearson"] for r in runs])),
                calibrated_std=float(
                    np.std([r["calibrated"]["weighted_pearson"] for r in runs], ddof=1)
                ),
                best_epochs=[r["best_epoch"] for r in runs],
                completed_epochs=[r["completed_epochs"] for r in runs],
                capped_runs=sum(r["stop_reason"] == "maximum_epochs_reached" for r in runs),
                total_fit_seconds=sum(r["fit_seconds"] for r in runs),
            )
        )
    comparisons = []
    for name, arm in cfg.variants.items():
        if arm.comparator is None:
            continue
        baseline = arm.comparator
        for kind in ("raw", "calibrated"):
            candidate = np.stack([cached[name, seed, kind] for seed in cfg.seeds])
            control = np.stack([cached[baseline, seed, kind] for seed in cfg.seeds])
            differences = np.array(
                [
                    indexed[name, seed][kind]["weighted_pearson"]
                    - indexed[baseline, seed][kind]["weighted_pearson"]
                    for seed in cfg.seeds
                ]
            )
            rng = np.random.default_rng(cfg.bootstrap.seed)
            samples = []
            for _ in range(cfg.bootstrap.replicates):
                selected_seeds = rng.integers(0, len(cfg.seeds), size=len(cfg.seeds))
                selected_batches = rng.integers(0, 937, size=937)
                a = candidate[selected_seeds][:, selected_batches].sum(axis=1)
                b = control[selected_seeds][:, selected_batches].sum(axis=1)
                samples.append(float(np.mean(score(a) - score(b))))
            comparisons.append(
                dict(
                    variant=name,
                    comparator=baseline,
                    kind=kind,
                    paired_seed_deltas=differences.tolist(),
                    mean_delta=float(differences.mean()),
                    positive_seeds=int((differences > 0).sum()),
                    hierarchical_bootstrap_ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
                )
            )
    report = dict(
        status="verified",
        runs=len(results),
        independent_score_checks=len(errors),
        maximum_score_error=max(errors),
        summaries=summaries,
        comparisons=comparisons,
        limitations=(
            "Only three training seeds. Previously reused validation. Epoch and calibration "
            "selection use discovery only. Exploratory intervals, no multiple-comparison "
            "correction. Capped runs do not establish convergence."
        ),
    )
    (OUT / "analysis.json").write_text(json.dumps(report, indent=2))
    with (OUT / "summary.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["variant", "raw_mean", "raw_std", "calibrated_mean", "calibrated_std", "capped_runs"]
        )
        for row in summaries:
            writer.writerow(
                [
                    row[k]
                    for k in [
                        "variant",
                        "raw_mean",
                        "raw_std",
                        "calibrated_mean",
                        "calibrated_std",
                        "capped_runs",
                    ]
                ]
            )
    lines = [
        "# Итоги проверки гипотез GRU v4",
        "",
        "| Вариант | Raw WP, среднее ± SD | Calibrated WP | Лучшие эпохи |",
        "| --- | ---: | ---: | --- |",
    ]
    for row in summaries:
        lines.append(
            f"| {row['variant']} | {row['raw_mean']:.6f} ± {row['raw_std']:.6f} | "
            f"{row['calibrated_mean']:.6f} | {row['best_epochs']} |"
        )
    lines += ["", "## Парные сравнения raw WP", ""]
    for row in comparisons:
        if row["kind"] == "raw":
            low, high = row["hierarchical_bootstrap_ci95"]
            lines.append(
                f"- {row['variant']} − {row['comparator']}: {row['mean_delta']:+.6f}; "
                f"CI [{low:+.6f}, {high:+.6f}]; выигрыш в {row['positive_seeds']}/3 seed."
            )
    lines += [
        "",
        "Интервалы исследовательские: три seed, повторно использовавшийся validation, "
        "без поправки на множественность. Достижение лимита эпох не считается сходимостью.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
