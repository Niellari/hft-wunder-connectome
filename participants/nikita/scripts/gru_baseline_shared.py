"""Baseline ONNX fine-tuning example backed by the shared hft trainer."""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper

from hft.data import SequenceDataset
from hft.models.base import PyTorchModel
from hft.models.gru import GRUModel, GRUNetwork
from hft.models.training import TrainingConfig
from hft.scripts.workflows import calibration_split as deterministic_split
from hft.submission.export import export_gru


def sigmoid_head(raw: np.ndarray, a: float, b: float) -> np.ndarray:
    """Map an unbounded model output to the competition's (-2, 2) interval."""
    return 2.0 * np.tanh((a * raw + b) / 2.0)


def _torch_gate_order(value: np.ndarray) -> np.ndarray:
    """Map ONNX GRU gate rows (z, r, h) to PyTorch order (r, z, n)."""
    return np.concatenate([value[128:256], value[:128], value[256:384]], axis=0).copy()


def transfer_baseline(onnx_path: Path) -> GRUNetwork:
    """Transfer the two canonical starterpack GRU layers and regression head."""
    graph = onnx.load(str(onnx_path)).graph
    initializers = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    gru_nodes = [node for node in graph.node if node.op_type == "GRU"]
    if len(gru_nodes) != 2:
        raise ValueError("baseline must have exactly two GRU nodes")
    network = GRUNetwork(hidden_size=128, num_layers=2, dropout=0.0, input_size=112)
    with torch.no_grad():
        for layer, node in enumerate(gru_nodes):
            attrs = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
            if attrs.get("hidden_size") != 128 or attrs.get("linear_before_reset") != 1:
                raise ValueError("unexpected ONNX GRU attributes")
            w, r, b = (initializers[node.input[i]] for i in (1, 2, 3))
            input_size = 112 if layer == 0 else 128
            if w.shape != (1, 384, input_size) or r.shape != (1, 384, 128) or b.shape != (1, 768):
                raise ValueError("unexpected ONNX GRU weight shape")
            for name, source in (
                (f"weight_ih_l{layer}", _torch_gate_order(w[0])),
                (f"weight_hh_l{layer}", _torch_gate_order(r[0])),
                (f"bias_ih_l{layer}", _torch_gate_order(b[0, :384])),
                (f"bias_hh_l{layer}", _torch_gate_order(b[0, 384:])),
            ):
                getattr(network.gru, name).copy_(torch.from_numpy(source))
        head_nodes = [node for node in graph.node if node.op_type == "MatMul"]
        if len(head_nodes) != 1:
            raise ValueError("baseline must have one linear head")
        head_weight = initializers[head_nodes[0].input[1]]
        head_bias = initializers["reg_head.bias"]
        if head_weight.shape != (128, 2) or head_bias.shape != (2,):
            raise ValueError("unexpected ONNX head shape")
        network.head.weight.copy_(torch.from_numpy(head_weight.T.copy()))
        network.head.bias.copy_(torch.from_numpy(head_bias.copy()))
    return network.eval()


def verify_transfer(
    onnx_path: Path,
    network: GRUNetwork,
    sequences: list[np.ndarray],
    *,
    tolerance: float = 1e-4,
) -> dict[str, float]:
    """Compare sequential ONNX and PyTorch outputs and states after each step."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    network = network.cpu().eval()
    max_prediction_error = 0.0
    max_state_error = 0.0
    with torch.inference_mode():
        for sequence in sequences:
            if sequence.ndim != 2 or sequence.shape[1] != 112:
                raise ValueError("verification sequences must have 112 features")
            h0 = np.zeros((1, 1, 128), np.float32)
            h1 = np.zeros((1, 1, 128), np.float32)
            torch_state = network.initial_state(1)
            for row in sequence:
                prediction, h0, h1 = session.run(
                    None,
                    {"features": row.reshape(1, 1, 112), "hidden_0": h0, "hidden_1": h1},
                )
                torch_prediction, torch_state = network(
                    torch.from_numpy(row.reshape(1, 1, 112)), torch_state
                )
                max_prediction_error = max(
                    max_prediction_error,
                    float(np.max(np.abs(prediction - torch_prediction.numpy()))),
                )
                onnx_state = np.concatenate([h0, h1], axis=0)
                max_state_error = max(
                    max_state_error,
                    float(np.max(np.abs(onnx_state - torch_state.numpy()))),
                )
    if max(max_prediction_error, max_state_error) > tolerance:
        raise ValueError(
            f"ONNX transfer mismatch: prediction={max_prediction_error:.6g}, "
            f"state={max_state_error:.6g}"
        )
    return {"max_prediction_error": max_prediction_error, "max_state_error": max_state_error}


def file_sha256(path: Path) -> str:
    """Hash an input file in bounded memory for checkpoint provenance."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fit_linear(raw: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    weights = np.abs(np.clip(target, -2, 2)).astype(np.float64)
    design = np.column_stack([raw.astype(np.float64), np.ones(len(raw))])
    solution = np.linalg.lstsq(
        design * np.sqrt(weights)[:, None], target.astype(np.float64) * np.sqrt(weights), rcond=None
    )[0]
    return float(solution[0]), float(solution[1])


def _fit_sigmoid(
    raw: np.ndarray, target: np.ndarray, initial: tuple[float, float]
) -> tuple[float, float]:
    x = torch.from_numpy(raw.astype(np.float64))
    y = torch.from_numpy(target.astype(np.float64))
    w = y.clamp(-2.0, 2.0).abs()
    parameters = torch.nn.Parameter(torch.tensor(initial, dtype=torch.float64))
    optimizer = torch.optim.LBFGS([parameters], lr=1.0, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        prediction = 2.0 * torch.tanh((parameters[0] * x + parameters[1]) / 2.0)
        loss = (w * (prediction - y).square()).sum() / w.sum().clamp_min(1e-8)
        loss.backward()
        return loss

    result = optimizer.step(closure)
    if not torch.isfinite(result) or not torch.isfinite(parameters).all():
        raise ValueError("sigmoid fit produced nonfinite coefficients")
    return float(parameters[0].detach()), float(parameters[1].detach())


def apply_head(raw: np.ndarray, kind: str, coefficients: list[list[float]] | None) -> np.ndarray:
    """Apply a separate two-parameter transform to each target."""
    if kind == "raw":
        return raw.copy()
    if coefficients is None or len(coefficients) != 2:
        raise ValueError("head needs two coefficient pairs")
    result = np.empty_like(raw, dtype=np.float32)
    for side, (a, b) in enumerate(coefficients):
        result[:, side] = (
            a * raw[:, side] + b
            if kind == "linear"
            else sigmoid_head(raw[:, side], a, b)
            if kind == "sigmoid"
            else np.nan
        )
    if not np.isfinite(result).all():
        raise ValueError("head produced nonfinite predictions or has an unknown kind")
    return result


def fit_and_score_heads(
    model: PyTorchModel,
    valid_path: Path,
    mask_path: Path,
    work_dir: Path,
    *,
    model_path: Path,
    device: str = "cpu",
    seed: int = 20261105,
) -> dict:
    """Fit on discovery IDs and compare all three outputs on disjoint verification IDs."""
    from hft.utils import weighted_pearson

    work_dir = Path(work_dir)
    data = SequenceDataset(valid_path, mask_path=mask_path)
    discovery, verification = deterministic_split(list(data.sequence_ids), seed)
    hashes = {
        "model": file_sha256(model_path),
        "valid": file_sha256(valid_path),
        "mask": file_sha256(mask_path),
    }
    cache_key = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    cache = work_dir / "validation-cache" / cache_key
    cache.mkdir(parents=True, exist_ok=True)
    pending = [seq for seq in data.sequence_ids if not (cache / f"{seq}.npz").exists()]
    predictions = model.predict_on_device(data.select(pending), device=device, batch_size=1)
    for index, output in enumerate(predictions):
        batch, raw = output.sequence, output.predictions
        if batch.targets is None or batch.is_scored is None:
            raise ValueError("validation needs targets and official is_scored mask")
        entry = cache / f"{batch.seq_ix}.npz"
        selected = batch.need_prediction & batch.is_scored
        if not np.isfinite(raw).all():
            raise ValueError(f"nonfinite prediction for seq_ix={batch.seq_ix}")
        temporary = entry.with_suffix(".tmp.npz")
        np.savez(temporary, raw=raw[selected], target=batch.targets[selected])
        os.replace(temporary, entry)
        if (index + 1) % 50 == 0:
            print(f"validation cached {index + 1}/{len(pending)} sequences", flush=True)
    arrays = {}
    for role, ids in (("discovery", discovery), ("verification", verification)):
        raw_parts, target_parts = [], []
        for seq in ids:
            with np.load(cache / f"{seq}.npz") as item:
                raw_parts.append(item["raw"])
                target_parts.append(item["target"])
        arrays[role] = (np.concatenate(raw_parts), np.concatenate(target_parts))
    fit_raw, fit_target = arrays["discovery"]
    linear = [list(_fit_linear(fit_raw[:, side], fit_target[:, side])) for side in range(2)]
    sigmoid = [
        list(_fit_sigmoid(fit_raw[:, side], fit_target[:, side], tuple(linear[side])))
        for side in range(2)
    ]
    verify_raw, verify_target = arrays["verification"]
    coefficients = {"raw": None, "linear": linear, "sigmoid": sigmoid}
    scores = {}
    for kind, pairs in coefficients.items():
        prediction = apply_head(verify_raw, kind, pairs)
        sides = [weighted_pearson(verify_target[:, side], prediction[:, side]) for side in range(2)]
        scores[kind] = {"t0": sides[0], "t1": sides[1], "weighted_pearson": sum(sides) / 2}
    report = {
        "split_seed": seed,
        "discovery_ids": discovery,
        "verification_ids": verification,
        "discovery_rows": len(fit_raw),
        "verification_rows": len(verify_raw),
        "input_sha256": hashes,
        "coefficients": coefficients,
        "scores": scores,
        "note": "verification is disjoint in this run; historical validation reuse remains",
    }
    output = work_dir / "heads-report.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


SOLUTION_SOURCE = '''"""Autonomous streaming CPU solution for a fine-tuned GRU and optional head."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


class PredictionModel:
    def __init__(self):
        root = Path(__file__).resolve().parent
        self.head = json.loads((root / "head.json").read_text(encoding="utf-8"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(root / "model.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.current_seq_ix = None
        self.previous_step = None
        self.hidden = np.zeros((2, 1, 128), dtype=np.float32)

    def predict(self, data_point):
        seq, step = int(data_point.seq_ix), int(data_point.step_in_seq)
        if seq != self.current_seq_ix:
            if step != 0:
                raise ValueError("new sequence must start at step zero")
            self.hidden.fill(0)
            self.current_seq_ix = seq
            self.previous_step = None
        if self.previous_step is not None and step != self.previous_step + 1:
            raise ValueError("steps must be consecutive")
        if not 0 <= step < 20000 or bool(data_point.need_prediction) != (step >= 99):
            raise ValueError("invalid step or warm-up flag")
        features = np.asarray(data_point.state, dtype=np.float32)
        if features.shape != (112,) or not np.isfinite(features).all():
            raise ValueError("expected 112 finite features")
        output, self.hidden = self.session.run(
            ["prediction", "next_hidden"],
            {"features": features.reshape(1, 1, 112), "hidden": self.hidden},
        )
        self.previous_step = step
        if not data_point.need_prediction:
            return None
        raw = output[0, 0].astype(np.float32, copy=True)
        kind = self.head["kind"]
        if kind != "raw":
            for side, (a, b) in enumerate(self.head["coefficients"]):
                value = float(a) * float(raw[side]) + float(b)
                if kind == "linear":
                    raw[side] = value
                elif kind == "sigmoid":
                    raw[side] = 2.0 * np.tanh(value / 2.0)
                else:
                    raise ValueError("unknown head kind")
        if not np.isfinite(raw).all():
            raise ValueError("nonfinite prediction")
        return raw
'''


def export_submissions(
    model: GRUModel,
    work_dir: Path,
    report: dict,
    *,
    kinds: tuple[str, ...] = ("raw", "linear", "sigmoid"),
) -> list[Path]:
    """Export one-step ONNX and three independently runnable CPU submissions."""
    import importlib.util
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    network = model.network.cpu().eval()
    onnx_path = work_dir / "gru-after-one-pass.onnx"
    if not onnx_path.exists():
        export_gru(model, onnx_path)
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    sample = np.random.default_rng(7).normal(size=(110, 112)).astype(np.float32)
    hidden = np.zeros((2, 1, 128), np.float32)
    torch_hidden = network.initial_state(1)
    with torch.inference_mode():
        for row in sample:
            actual, hidden = session.run(
                None, {"features": row.reshape(1, 1, 112), "hidden": hidden}
            )
            expected, torch_hidden = network(torch.from_numpy(row.reshape(1, 1, 112)), torch_hidden)
            np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(hidden, torch_hidden.numpy(), rtol=1e-4, atol=1e-5)
    paths = []
    if not kinds or any(kind not in {"raw", "linear", "sigmoid"} for kind in kinds):
        raise ValueError("unknown or empty submission kind selection")
    for kind in kinds:
        head = {"kind": kind, "coefficients": report["coefficients"][kind]}
        target = work_dir / f"submission-{kind}.zip"
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("solution.py", SOLUTION_SOURCE)
            archive.write(onnx_path, "model.onnx")
            archive.writestr("head.json", json.dumps(head, allow_nan=False))
        with TemporaryDirectory() as temporary:
            with zipfile.ZipFile(target) as archive:
                if set(archive.namelist()) != {"solution.py", "model.onnx", "head.json"}:
                    raise ValueError("unexpected submission ZIP contents")
                archive.extractall(temporary)
            spec = importlib.util.spec_from_file_location(
                "solution", Path(temporary) / "solution.py"
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            predictor = module.PredictionModel()
            for index, row in enumerate(sample):
                value = predictor.predict(
                    SimpleNamespace(
                        seq_ix=1,
                        step_in_seq=index,
                        need_prediction=index >= 99,
                        state=row,
                    )
                )
                if index < 99 and value is not None:
                    raise ValueError("submission returned warm-up prediction")
            expected = apply_head(actual[0, 0][None], kind, head["coefficients"])[0]
            np.testing.assert_allclose(value, expected, rtol=1e-4, atol=1e-5)
            predictor.predict(
                SimpleNamespace(seq_ix=2, step_in_seq=0, need_prediction=False, state=sample[0])
            )
        paths.append(target)
    return paths


def load_baseline_model(onnx_path: Path) -> GRUModel:
    """Create a trainable GRU with the verified starterpack ONNX parameters."""
    model = GRUModel(input_size=112, hidden_size=128, num_layers=2)
    model.network.load_state_dict(transfer_baseline(Path(onnx_path)).state_dict())
    model.fitted = True  # The shared trainer's finetune mode preserves these weights.
    model.provenance = {"baseline_onnx_sha256": file_sha256(onnx_path)}
    return model


def _baseline_source_sha256(provenance: dict) -> str:
    """Find the original ONNX identity after shared finetune stages nest provenance."""
    pending = [provenance]
    while pending:
        item = pending.pop()
        if not isinstance(item, dict):
            continue
        source = item.get("baseline_onnx_sha256")
        if isinstance(source, str) and source:
            return source
        pending.extend(value for value in item.values() if isinstance(value, dict))
    raise ValueError("model has no baseline ONNX provenance")


def train_one_pass(
    model: GRUModel,
    train_path: Path,
    work_dir: Path,
    *,
    device: str = "cpu",
    batch_size: int = 16,
    chunk_length: int = 256,
    learning_rate: float = 1e-4,
    loss_name: str = "weighted_mse",
    checkpoint_every_groups: int = 25,
    max_sequences: int | None = None,
) -> tuple[GRUModel, dict]:
    """Fine-tune through GRUModel.fit; resume from the last shared checkpoint."""
    if checkpoint_every_groups < 1:
        raise ValueError("checkpoint_every_groups must be positive")
    if loss_name not in {"weighted_mse", "tail_weighted_mse"}:
        raise ValueError("unknown Kaggle training loss")
    data = SequenceDataset(Path(train_path), max_sequences=max_sequences)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    artifact = work_dir / "trained-model"
    run_root = work_dir / "training-runs"
    identity = {
        "baseline_onnx_sha256": _baseline_source_sha256(model.provenance),
        "train_sha256": file_sha256(train_path),
        "sequence_ids": list(data.sequence_ids),
        "batch_size": batch_size,
        "chunk_length": chunk_length,
        "learning_rate": learning_rate,
        "max_sequences": max_sequences,
    }
    if loss_name != "weighted_mse":
        identity["loss_name"] = loss_name
    manifest = work_dir / "training-inputs.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("training inputs differ from the previous Kaggle run")
    elif artifact.exists() or run_root.exists():
        raise ValueError("training artifacts exist without a matching input manifest")
    else:
        manifest.write_text(json.dumps(identity, indent=2, allow_nan=False))

    if artifact.exists():
        restored = GRUModel.load(artifact)
        return restored, {
            "artifact": str(artifact),
            "trained_sequences": len(data.sequence_ids),
            "history": asdict(restored.history[-1]),
            "reused": True,
        }

    run_root.mkdir(exist_ok=True)
    runs = sorted(run_root.glob("run-*"))
    checkpoints = sorted(
        (checkpoint for run in runs for checkpoint in run.glob("batch-*")),
        key=lambda path: (int(path.name.removeprefix("batch-")), path.parent.name),
    )
    mode = "resume" if checkpoints else "finetune"
    if checkpoints:
        model = GRUModel.load(checkpoints[-1])
    elif not model.fitted:
        raise ValueError("initial ONNX weights must be loaded before fine-tuning")
    config = TrainingConfig(
        epochs=1,
        batch_size=batch_size,
        chunk_length=chunk_length,
        learning_rate=learning_rate,
        weight_decay=0.0,
        gradient_clip=1.0,
        device=device,
        seed=42,
        mode=mode,
        loss={"name": loss_name},
        checkpoint_every_batches=checkpoint_every_groups * batch_size,
        log_every_sequences=batch_size,
        train_history_every_batches=batch_size,
        validation_every_batches=0,
        stability={"mode": "raise"},
    )
    model.fit(data, training=config, checkpoint_dir=run_root / f"run-{len(runs) + 1:04d}")
    model.save(artifact)
    return model, {
        "artifact": str(artifact),
        "trained_sequences": len(data.sequence_ids),
        "history": asdict(model.history[-1]),
        "reused": False,
    }
