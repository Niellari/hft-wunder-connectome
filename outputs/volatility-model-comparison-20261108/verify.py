"""Verify new model scores with the project scorer and independent loss arithmetic."""

import hashlib
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from hft.utils import weighted_pearson

OUT = Path(__file__).resolve().parent
CFG = OmegaConf.load(OUT / "config.yaml")


def main():
    assert json.loads((OUT / "status.json").read_text())["phase"] == "completed"
    scores = json.loads((OUT / "scores.json").read_text())
    assert len(scores) == 30
    regime = np.load(CFG.regimes)
    reference = np.load(
        Path(CFG.gru_reference) / "chunk256_accum4/seed-42/verification-predictions.npz"
    )
    ids, y = reference["seq_ix"], reference["targets"]
    selected = np.isin(regime["seq_ix"], np.unique(ids))
    np.testing.assert_array_equal(regime["seq_ix"][selected], ids)
    np.testing.assert_array_equal(regime["targets"][selected], y)
    groups = regime["regimes"][selected]
    assert len(ids) == 1781904 and len(np.unique(ids)) == 937
    assert len(list((OUT / "tree-batches").glob("*.npz"))) == 937
    errors = []
    hashes = {}
    for name, artifact in CFG.models.items():
        if name.startswith("deeplob"):
            z = np.load(OUT / f"{name}.npz")
            np.testing.assert_array_equal(z["seq_ix"], ids)
            np.testing.assert_array_equal(z["targets"], y)
            p = z["predictions"]
        else:
            parts, targets = [], []
            for seq in ids[np.r_[True, ids[1:] != ids[:-1]]]:
                z = np.load(OUT / "tree-batches" / f"{seq}.npz")
                parts.append(z[name])
                targets.append(z["targets"])
            np.testing.assert_array_equal(np.concatenate(targets), y)
            p = np.concatenate(parts)
        for row in [r for r in scores if r["model"] == name]:
            mask = np.ones(len(y), dtype=bool) if row["group"] == -1 else groups == row["group"]
            assert mask.sum() == row["rows"]
            yy, pp = y[mask], p[mask]
            wp = np.mean([weighted_pearson(yy[:, j], pp[:, j]) for j in range(2)])
            errors.append(abs(wp - row["wp"]))
            delta = (pp.astype(np.float64) - yy).ravel()
            mse = np.dot(delta, delta) / len(delta)
            errors.append(abs(mse - row["mse"]))
            weights = abs(np.clip(yy.astype(np.float64), -2, 2)).ravel()
            wmse = np.dot(weights, delta**2) / weights.sum()
            errors.append(abs(wmse - row["weighted_mse"]))
            clipped_delta = (
                np.clip(pp.astype(np.float64), -2, 2) - np.clip(yy.astype(np.float64), -2, 2)
            ).ravel()
            errors.append(
                abs(np.dot(clipped_delta, clipped_delta) / len(delta) - row["clipped_mse"])
            )
        hashes[name] = {
            str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in Path(artifact).iterdir()
            if f.is_file()
        }
    assert max(errors) < 1e-10
    assert all((OUT / f"{name}-preflight.json").exists() for name in ["deeplob_v5", "deeplob_v6"])
    report = dict(
        status="verified",
        compared_models=len(CFG.models),
        scored_rows=len(y),
        batches=937,
        independent_metric_checks=len(errors),
        maximum_metric_error=max(errors),
        artifact_sha256=hashes,
        code_sha256={
            n: hashlib.sha256((OUT / n).read_bytes()).hexdigest()
            for n in ["run.py", "verify.py", "config.yaml"]
        },
    )
    (OUT / "verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("sha256")}, indent=2))


if __name__ == "__main__":
    main()
