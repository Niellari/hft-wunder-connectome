"""Independently rescore saved predictions and bootstrap paired batch differences."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

OUT = Path(__file__).resolve().parent


def score_from_moments(moments: np.ndarray) -> np.ndarray:
    """Compute per-target weighted Pearson from additive float64 statistics."""
    weight, sy, sp, syy, spp, syp = np.moveaxis(moments, -2, 0)
    cross = syp - sy * sp / weight
    vy = np.maximum(syy - sy * sy / weight, 0)
    vp = np.maximum(spp - sp * sp / weight, 0)
    denom = np.sqrt(vy * vp)
    return np.clip(np.divide(cross, denom, out=np.zeros_like(cross), where=denom > 0), -1, 1)


def batch_moments(targets: np.ndarray, predictions: np.ndarray, starts: np.ndarray):
    """Aggregate scored rows by their original project batch."""
    y = np.clip(targets.astype(np.float64), -2, 2)
    p = np.clip(predictions.astype(np.float64), -2, 2)
    w = np.abs(y)
    sums = [
        np.add.reduceat(v, starts, axis=0)
        for v in (w, w * y, w * p, w * y * y, w * p * p, w * y * p)
    ]
    return np.stack(sums, axis=1)


def main() -> None:
    """Write numerical checks, paired intervals and a compact experiment report."""
    cfg = OmegaConf.load(OUT / "config.yaml")
    results = json.loads((OUT / "results.json").read_text())["variants"]
    assert [row["variant"] for row in results] == list(cfg.variants)
    assert len({r["initial_weights_sha256"] for r in results}) == 1
    assert {r["train_batches"] for r in results} == {10607}
    assert {r["optimizer_steps"] for r in results} == {26228}
    staged = next(r for r in results if r["variant"] == "mse_then_weighted")
    assert staged["weighted_steps"] == 13114
    # The scheduled run must reproduce the MSE trajectory before its switch.
    trajectories = {name: {} for name in cfg.variants}
    active = 0
    for line in (OUT / "run.log").read_text().splitlines():
        if line.startswith("epoch=") and "seq=" in line and "epoch_end" not in line:
            batch = int(line.split("seq=")[1].split()[0])
            trajectories[cfg.variants[active]][batch] = line.split(" | elapsed=")[0]
        elif line.startswith('{"event": "variant_finished"'):
            active += 1
    matched_prefix = [batch for batch in trajectories["mse"] if batch <= 5312]
    assert len(matched_prefix) == 10
    for batch in matched_prefix:
        assert trajectories["mse"][batch] == trajectories["mse_then_weighted"][batch]
    ids = targets = None
    moments, checks = {}, []
    for result in results:
        name = result["variant"]
        path = OUT / name / "verification-predictions.npz"
        data = np.load(path)
        if ids is None:
            ids, targets = data["seq_ix"], data["targets"]
        else:
            np.testing.assert_array_equal(ids, data["seq_ix"])
            np.testing.assert_array_equal(targets, data["targets"])
        starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        assert len(starts) == 937
        assert len(ids) == 1781904
        raw = data["predictions"]
        adjusted = raw * np.asarray(result["calibration"]["a"], np.float32)
        adjusted = adjusted + np.asarray(result["calibration"]["b"], np.float32)
        for kind, predictions in (("raw", raw), ("calibrated", adjusted)):
            stats = batch_moments(targets, predictions, starts)
            moments[name, kind] = stats
            scores = score_from_moments(stats.sum(axis=0))
            expected = np.array([result[kind]["t0"], result[kind]["t1"]])
            np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-10)
            checks.append(
                dict(variant=name, kind=kind, max_error=float(np.max(np.abs(scores - expected))))
            )
        result["prediction_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    rng = np.random.default_rng(cfg.bootstrap.seed)
    intervals = []
    baseline = "weighted_mse"
    for kind in ("raw", "calibrated"):
        names = [name for name in cfg.variants if name != baseline]
        deltas = {name: [] for name in names}
        for _ in range(cfg.bootstrap.replicates):
            selected = rng.integers(0, 937, size=937)
            base = score_from_moments(moments[baseline, kind][selected].sum(axis=0)).mean()
            for name in names:
                candidate = score_from_moments(moments[name, kind][selected].sum(axis=0)).mean()
                deltas[name].append(float(candidate - base))
        for name in names:
            low, high = np.quantile(deltas[name], [0.025, 0.975])
            intervals.append(
                dict(
                    variant=name,
                    kind=kind,
                    baseline=baseline,
                    delta=results[list(cfg.variants).index(name)][kind]["weighted_pearson"]
                    - results[list(cfg.variants).index(baseline)][kind]["weighted_pearson"],
                    ci95=[float(low), float(high)],
                )
            )
    report = dict(
        status="verified",
        independent_rescore=checks,
        mse_prefix_matching_intervals=len(matched_prefix),
        paired_bootstrap=intervals,
        bootstrap_replicates=cfg.bootstrap.replicates,
        limitations=(
            "One seed and one epoch. Intervals resample existing validation batches, "
            "not training seeds. Existing validation has been used before. "
            "Six exploratory comparisons, no multiplicity correction."
        ),
        variants=results,
    )
    (OUT / "analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    with (OUT / "results.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["variant", "raw_wp", "calibrated_wp", "train_seconds", "peak_cuda_allocated_mib"]
        )
        for row in results:
            writer.writerow(
                [
                    row["variant"],
                    row["raw"]["weighted_pearson"],
                    row["calibrated"]["weighted_pearson"],
                    row["train_seconds"],
                    row["peak_cuda_allocated_mib"],
                ]
            )
    print(
        json.dumps(
            dict(status="verified", checks=len(checks), paired_bootstrap=intervals), indent=2
        )
    )


if __name__ == "__main__":
    main()
