"""Independently verify group coverage and bootstrap whole verification batches."""

import hashlib
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

OUT = Path(__file__).resolve().parent
CFG = OmegaConf.load(OUT / "config.yaml")


def wp(stats):
    weight, sy, sp, syy, spp, syp = np.moveaxis(stats, -2, 0)
    covariance = syp - sy * sp / weight
    variance = (syy - sy * sy / weight) * (spp - sp * sp / weight)
    return (covariance / np.sqrt(np.maximum(variance, 0))).mean(axis=-1)


def main():
    assert json.loads((OUT / "status.json").read_text())["phase"] == "completed"
    fit = json.loads((OUT / "fit.json").read_text())
    assert fit["train_batches"] == 10607
    data = np.load(OUT / "valid-regimes.npz")
    z = np.load(Path(CFG.reference) / "chunk256_accum4/seed-42/verification-predictions.npz")
    selected = np.isin(data["seq_ix"], np.unique(z["seq_ix"]))
    ids, groups = data["seq_ix"][selected], data["regimes"][selected]
    np.testing.assert_array_equal(ids, z["seq_ix"])
    expected_groups = np.searchsorted(fit["thresholds"], data["volatility"][selected], side="right")
    mature = data["steps"][selected] >= CFG.window
    # Float32 cache rounding could change values only extremely close to a threshold.
    mismatches = np.flatnonzero(expected_groups[mature] != groups[mature])
    assert len(mismatches) == 0
    assert np.all(groups[~mature] == 3)
    assert len(groups) == 1781904
    counts = np.bincount(groups, minlength=4)
    batch_ids = np.searchsorted(np.unique(ids), ids)[mature]
    block_group = batch_ids * 3 + groups[mature]
    stats = {}
    for variant in CFG.variants:
        per_seed = []
        for seed in CFG.seeds:
            predictions = np.load(
                Path(CFG.reference) / variant / f"seed-{seed}" / "verification-predictions.npz"
            )
            np.testing.assert_array_equal(predictions["seq_ix"], ids)
            y = np.clip(predictions["targets"][mature].astype(np.float64), -2, 2)
            p = np.clip(predictions["predictions"][mature].astype(np.float64), -2, 2)
            w = abs(y)
            moments = np.stack(
                [
                    np.column_stack(
                        [
                            np.bincount(block_group, weights=v[:, j], minlength=937 * 3)
                            for j in range(2)
                        ]
                    ).reshape(937, 3, 2)
                    for v in [w, w * y, w * p, w * y * y, w * p * p, w * y * p]
                ],
                axis=2,
            )
            per_seed.append(moments)
        stats[variant] = np.stack(per_seed)
    scores = json.loads((OUT / "scores.json").read_text())
    maximum_error = 0.0
    for variant, values in stats.items():
        actual = wp(values.sum(axis=1))
        for seed_index, seed in enumerate(CFG.seeds):
            for group in range(3):
                expected = next(
                    r["wp"]
                    for r in scores
                    if r["variant"] == variant
                    and r["seed"] == seed
                    and r["kind"] == "raw"
                    and r["mode"] == "regimes"
                    and r["group"] == group
                )
                maximum_error = max(maximum_error, abs(actual[seed_index, group] - expected))
    assert maximum_error < 1e-10
    rng = np.random.default_rng(42)
    samples = {variant: [] for variant in CFG.variants}
    for _ in range(1000):
        seeds = rng.integers(0, 3, 3)
        batches = rng.integers(0, 937, 937)
        for variant, values in stats.items():
            samples[variant].append(wp(values[seeds][:, batches].sum(axis=1)).mean(axis=0))
    samples = {k: np.array(v) for k, v in samples.items()}
    uncertainty = {}
    for variant, values in samples.items():
        uncertainty[variant] = dict(
            group_wp_ci95=np.quantile(values, [0.025, 0.975], axis=0).T.tolist(),
            high_minus_low_ci95=np.quantile(values[:, 2] - values[:, 0], [0.025, 0.975]).tolist(),
        )
    uncertainty["accum4_minus_baseline"] = np.quantile(
        samples["chunk256_accum4"] - samples["baseline"], [0.025, 0.975], axis=0
    ).T.tolist()
    batches = json.loads((OUT / "valid-batches.json").read_text())
    reference_batches = [r for r in batches if r["seq_ix"] in set(np.unique(ids).tolist())]
    report = dict(
        status="verified",
        scored_rows=int(counts.sum()),
        group_counts=counts.tolist(),
        group_fractions=(counts / counts.sum()).tolist(),
        batches_with_all_three_regimes=sum(
            all(n > 0 for n in r["scored_counts"][:3]) for r in reference_batches
        ),
        independent_group_score_max_error=maximum_error,
        bootstrap=uncertainty,
        limitations="Exploratory hierarchical bootstrap: 3 training seeds, 937 whole "
        "verification batches, 1000 replicates, reused validation; no multiplicity correction.",
        code_sha256={
            name: hashlib.sha256((OUT / name).read_bytes()).hexdigest()
            for name in ["run.py", "verify.py", "config.yaml"]
        },
    )
    (OUT / "verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
