"""Independent integrity and compact-metric verification for the ZIP."""
from __future__ import annotations

import hashlib
import json
import py_compile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weighted_pearson(y: np.ndarray, prediction: np.ndarray) -> float:
    y = np.clip(np.asarray(y, np.float32), -2, 2).astype(np.float64)
    prediction = np.clip(np.asarray(prediction, np.float32), -2, 2).astype(np.float64)
    weight = np.abs(y)
    total = weight.sum()
    y_centered = y - np.dot(weight, y) / total
    p_centered = prediction - np.dot(weight, prediction) / total
    denominator = np.sqrt(np.dot(weight, y_centered * y_centered) * np.dot(weight, p_centered * p_centered))
    return float(np.clip(np.dot(weight, y_centered * p_centered) / denominator, -1, 1))


def score(y: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    values = [weighted_pearson(y[:, k], prediction[:, k]) for k in range(2)]
    return {"rows": len(y), "t0": values[0], "t1": values[1], "global_wp": sum(values) / 2}


def calibrated(prediction: np.ndarray, params: list[dict]) -> np.ndarray:
    out = np.empty_like(prediction, dtype=np.float32)
    for target in range(2):
        out[:, target] = params[target]["slope"] * prediction[:, target] + params[target]["intercept"]
    return out


def calculate_metrics(sample: dict[str, np.ndarray], config: dict) -> dict[str, dict]:
    y = sample["target"]
    raw = {name: sample[name] for name in ("onnx", "a", "b")}
    cal = {name: calibrated(raw[name], config["calibration"][name]) for name in raw}
    result = {}
    for name in raw:
        result[f"{name}_raw"] = score(y, raw[name])
        result[f"{name}_calibrated"] = score(y, cal[name])
    for name in ("a", "b"):
        alpha = config["blends"][name]["alpha_boost"]
        result[f"constant_{name}"] = score(y, cal["onnx"] + alpha * (cal[name] - cal["onnx"]))
    route_names = sample["router_names"].astype(str).tolist()
    for budget, route in config["routers"].items():
        if route["direction"] == "all":
            selected = np.ones(len(y), dtype=bool)
        else:
            values = sample["router"][:, route_names.index(route["feature"])]
            selected = values >= route["threshold"] if route["direction"] == "high" else values <= route["threshold"]
        prediction = cal["onnx"].copy()
        alpha = config["blends"]["a"]["alpha_boost"] * route["gamma"]
        prediction[selected] += alpha * (cal["a"][selected] - cal["onnx"][selected])
        result[f"routed_{budget}"] = {"selected_share": float(selected.mean()), **score(y, prediction)}
    return result


def main() -> None:
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["sha256"].items():
        path = ROOT / relative
        if not path.is_file():
            raise SystemExit(f"MISSING: {relative}")
        actual = sha256(path)
        if actual != expected:
            raise SystemExit(f"HASH MISMATCH: {relative}")

    py_compile.compile(str(ROOT / "solution/joint_inference_solution.py"), doraise=True)
    config = json.loads((ROOT / "config/solution_config.json").read_text(encoding="utf-8"))
    expected = json.loads((ROOT / "evidence/sample_metrics.json").read_text(encoding="utf-8"))
    with np.load(ROOT / "evidence/verification_sample.npz", allow_pickle=False) as archive:
        sample = {name: archive[name] for name in archive.files}
    actual = calculate_metrics(sample, config)
    if actual.keys() != expected.keys():
        raise SystemExit("METRIC SET MISMATCH")
    for variant, metrics in actual.items():
        for key, value in metrics.items():
            expected_value = expected[variant][key]
            if isinstance(value, float) and not np.isclose(value, expected_value, rtol=0, atol=2e-12):
                raise SystemExit(f"METRIC MISMATCH: {variant}.{key}: {value} != {expected_value}")
            if isinstance(value, int) and value != expected_value:
                raise SystemExit(f"METRIC MISMATCH: {variant}.{key}: {value} != {expected_value}")
    print(json.dumps({"status": "PASS", "files": len(manifest["sha256"]), "sample_rows": len(sample["target"]), "variants": len(actual)}))


if __name__ == "__main__":
    main()
