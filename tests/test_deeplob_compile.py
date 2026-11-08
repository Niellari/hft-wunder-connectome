"""Training-only feature compilation, artifacts and streaming compatibility."""

import logging
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from test_deeplob import small_model

from hft.models import load_model

NAMES = ["p_ema_4_i0_p0", "vt_delta_16_i1_v4"]
MODES = ("off", "compile", "compile_cuda_graphs")


def test_fit_batch_uses_active_execution_network(monkeypatch):
    from hft.models import TrainingConfig, deeplob

    model = small_model(extra_feature_names=NAMES, feature_compile="off")
    execution_network = object()
    model._execution_network = execution_network
    observed = []

    def capture(network, batches, **kwargs):
        observed.append(network)
        return "trained"

    monkeypatch.setattr(deeplob, "fit_recurrent_batch", capture)
    result = model.fit_batch(
        (object(),),
        optimizer=torch.optim.AdamW(model.network.parameters()),
        training=TrainingConfig(),
    )

    assert result == "trained"
    assert observed == [execution_network]


@pytest.mark.parametrize("mode", MODES)
def test_compile_mode_roundtrip_is_runtime_only(tmp_path, mode):
    # Arrange
    model = small_model(extra_feature_names=NAMES, feature_compile=mode)
    architecture = model.architecture.copy()
    model.fitted = True

    # Act
    model.save(tmp_path / "artifact")
    loaded = load_model(tmp_path / "artifact")
    loaded.feature_compile = "off" if mode != "off" else "compile"

    # Assert
    assert model.feature_compile == mode
    assert loaded.feature_compile != mode
    assert "feature_compile" not in architecture
    assert loaded.architecture == architecture
    assert model.resolved_config["runtime"]["feature_compile"] == mode
    assert loaded.resolved_config["runtime"]["feature_compile"] == loaded.feature_compile
    for key, value in model.network.state_dict().items():
        torch.testing.assert_close(value, loaded.network.state_dict()[key], rtol=0, atol=0)


def test_compile_default_and_legacy_artifact(tmp_path, monkeypatch):
    # Arrange
    model = small_model(extra_feature_names=NAMES)
    model.fitted = True
    model.save(tmp_path / "artifact")
    path = tmp_path / "artifact/metadata.yaml"
    metadata = OmegaConf.load(path)
    metadata.resolved_config.pop("runtime", None)
    OmegaConf.save(metadata, path)
    monkeypatch.setattr(torch, "compile", lambda *a, **k: pytest.fail("load must stay eager"))

    # Act
    loaded = load_model(tmp_path / "artifact")

    # Assert
    assert model.feature_compile == "compile"
    assert loaded.feature_compile == "off"


@pytest.mark.parametrize("mode", [None, True, False, "default", "reduce-overhead", "bad", 1])
def test_compile_rejects_invalid_mode(mode):
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="feature_compile"):
        small_model(feature_compile=mode)


def test_all_deeplob_presets_inherit_compile_default():
    # Arrange
    root = Path(__file__).resolve().parents[1] / "src/hft/configs"

    # Act
    with initialize_config_dir(config_dir=str(root), version_base=None):
        configs = [
            compose("workflow", overrides=["~models/gru@model", f"+models/deeplob@model=v{i}"])
            for i in range(1, 6)
        ]
        disabled = compose(
            "workflow",
            overrides=[
                "~models/gru@model",
                "+models/deeplob@model=v4",
                "model.feature_compile=off",
            ],
        )

    # Assert
    assert all(cfg.model.feature_compile == "compile" for cfg in configs)
    assert disabled.model.feature_compile == "off"


@pytest.mark.parametrize("loader", ["hft.models.load_model", "hft.models.DeepLOBModel.load"])
@pytest.mark.parametrize("override", [None, "compile", "off"])
def test_loader_workflow_preserves_or_overrides_mode(
    write_sequences, tmp_path, monkeypatch, loader, override
):
    # Arrange
    from hft.models.deeplob import DeepLOBModel
    from hft.scripts.workflows import train_from_config

    model = small_model(extra_feature_names=NAMES, feature_compile="compile_cuda_graphs")
    model.fitted = True
    model.save(tmp_path / "initial")
    source = write_sequences(ids=(11,))
    root = Path(__file__).resolve().parents[1] / "src/hft/configs"
    with initialize_config_dir(config_dir=str(root), version_base=None):
        cfg = compose("workflow")
    cfg.project_root = str(tmp_path)
    cfg.model = {
        "_target_": loader,
        "path": "initial",
        **({"feature_compile": override} if override is not None else {}),
    }
    cfg.data.train, cfg.data.valid = source.name, None
    cfg.outputs.artifact = "new"
    observed = []

    def fit(self, *args, **kwargs):
        observed.append(self.feature_compile)
        return self

    monkeypatch.setattr(DeepLOBModel, "fit", fit)

    # Act
    path = train_from_config(cfg)
    restored = load_model(path)

    # Assert
    expected = "compile_cuda_graphs" if override is None else override
    assert observed == [expected]
    assert restored.feature_compile == expected
    assert restored.architecture == model.architecture


@pytest.mark.parametrize("mode", ["compile", "compile_cuda_graphs"])
def test_adapter_keeps_graph_outputs_owned_and_routes_tails(monkeypatch, mode):
    # Arrange
    from hft.models.deeplob import _CompiledFeatureChunk

    branch = small_model(extra_feature_names=NAMES).network.extra_branch
    raw = torch.randn(2, 17, 112)
    state = branch.initial_state(2)
    expected, expected_state = branch.features(raw, state)
    captured = []
    storage = [None, None]

    def compile(function, **kwargs):
        def replay(x, history):
            captured.append(tuple(x.shape))
            outputs = function(x, history)
            if mode == "compile":
                return outputs
            for i, value in enumerate(outputs):
                if storage[i] is None:
                    storage[i] = value.clone()
                else:
                    storage[i].copy_(value)
            return tuple(storage)

        return replay

    monkeypatch.setattr(torch, "compile", compile)
    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", lambda: None)
    adapter = _CompiledFeatureChunk(branch, mode, (2, 17, 112))

    # Act
    values, history = adapter(raw, state)
    adapter(raw + 2, history)
    short, short_state = adapter(raw[:, :3], state)
    small, small_state = adapter(raw[:1], state[:1])

    # Assert
    torch.testing.assert_close(values, expected, rtol=0, atol=0)
    torch.testing.assert_close(history, expected_state, rtol=0, atol=0)
    for actual, reference in zip((short, short_state), branch.features(raw[:, :3], state)):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for actual, reference in zip((small, small_state), branch.features(raw[:1], state[:1])):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert captured == [(2, 17, 112), (2, 17, 112)]


@pytest.mark.parametrize("stage", ["create", "execute"])
def test_adapter_failure_is_safe_sticky_and_visible(monkeypatch, caplog, stage):
    # Arrange
    from hft.models.deeplob import _CompiledFeatureChunk

    branch = small_model(extra_feature_names=NAMES).network.extra_branch
    raw = torch.randn(2, 17, 112)
    initial = branch.initial_state(2)
    pristine = initial.clone()
    attempts = []

    def fail(*args, **kwargs):
        attempts.append(True)
        raise RuntimeError("test compiler unavailable")

    monkeypatch.setattr(torch, "compile", fail if stage == "create" else lambda *a, **k: fail)
    adapter = _CompiledFeatureChunk(branch, "compile", (2, 17, 112))

    # Act
    with caplog.at_level(logging.WARNING):
        first, state = adapter(raw, initial)
        second, final = adapter(raw, state)

    # Assert
    expected, expected_state = branch.features(raw, initial)
    last, last_state = branch.features(raw, expected_state)
    for actual, reference in zip(
        (first, state, second, final), (expected, expected_state, last, last_state)
    ):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(initial, pristine, rtol=0, atol=0)
    assert len(attempts) == 1 and adapter.disabled
    assert "effective=off" in caplog.text and "test compiler unavailable" in caplog.text


@pytest.mark.parametrize(
    "error",
    [
        torch.cuda.OutOfMemoryError("test OOM"),
        RuntimeError("CUDA error: device-side assert triggered"),
    ],
)
def test_adapter_propagates_cuda_faults(monkeypatch, error):
    # Arrange
    from hft.models.deeplob import _CompiledFeatureChunk

    branch = small_model(extra_feature_names=NAMES).network.extra_branch
    raw = torch.randn(1, 17, 112)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(torch, "compile", lambda *a, **k: fail)
    adapter = _CompiledFeatureChunk(branch, "compile", (1, 17, 112))

    # Act / Assert
    with pytest.raises(type(error), match=str(error)):
        adapter(raw, branch.initial_state(1))
    assert not adapter.disabled


@pytest.mark.parametrize("mode", MODES)
def test_cpu_fit_preserves_mode_and_never_compiles(write_sequences, monkeypatch, mode):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models import TrainingConfig

    model = small_model(extra_feature_names=NAMES, feature_compile=mode)
    batches = tuple(SequenceDataset(write_sequences(ids=(11,))))
    monkeypatch.setattr(torch, "compile", lambda *a, **k: pytest.fail("CPU must remain eager"))

    # Act
    model.fit(batches, training=TrainingConfig(chunk_length=5000, log_every_sequences=0))

    # Assert
    assert model.feature_compile == mode
    assert "_features_chunk" not in vars(model.network.extra_branch)
    assert model.network.extra_branch.mlp[0].weight.grad is not None


def test_checkpoint_resume_changes_mode_without_resetting_adamw(
    write_sequences, tmp_path, monkeypatch
):
    # Arrange
    from dataclasses import replace

    from hft.data import SequenceDataset
    from hft.models import TrainingConfig

    data = SequenceDataset(write_sequences(ids=(11,)))
    config = TrainingConfig(chunk_length=5000, log_every_sequences=0)
    model = small_model(extra_feature_names=NAMES, feature_compile="off")
    model.fit(data, val_data=data, training=config, checkpoint_dir=tmp_path / "first")
    loaded = load_model(tmp_path / "first/batch-0000000001")
    before = [v["step"].item() for v in loaded._resume_payload["optimizer"]["state"].values()]
    architecture = loaded.architecture.copy()
    loaded.feature_compile = "compile_cuda_graphs"
    monkeypatch.setattr(torch, "compile", lambda *a, **k: pytest.fail("CPU resume must stay eager"))

    # Act
    loaded.fit(
        data, val_data=data, training=replace(config, epochs=2), checkpoint_dir=tmp_path / "next"
    )
    final = load_model(tmp_path / "next/batch-0000000002")
    after = [v["step"].item() for v in final._resume_payload["optimizer"]["state"].values()]

    # Assert
    assert before and set(before) == {4} and set(after) == {8}
    assert final.architecture == architecture
    assert final.feature_compile == "compile_cuda_graphs"
    assert final._resume_state.next_epoch == 3


def test_onnx_is_byte_identical_across_runtime_modes(tmp_path, monkeypatch):
    # Arrange
    from hft.submission.export import export_deeplob

    model = small_model(extra_feature_names=NAMES)
    model.fitted = True
    monkeypatch.setattr(torch, "compile", lambda *a, **k: pytest.fail("ONNX must stay eager"))
    exports, predictions = [], []
    row = np.random.default_rng(40).normal(size=112).astype(np.float32)

    # Act
    for mode in MODES:
        model.feature_compile = mode
        path = export_deeplob(model, tmp_path / f"{mode}.onnx")
        exports.append(path.read_bytes())
        predictions.append(model.create_predictor().predict_step(row))

    # Assert
    assert exports[0] == exports[1] == exports[2]
    for prediction in predictions[1:]:
        np.testing.assert_array_equal(prediction, predictions[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["compile", "compile_cuda_graphs"])
@pytest.mark.parametrize("version", ["v4", "v5"])
def test_cuda_compiled_features_match_three_adamw_steps(mode, version):
    # Arrange
    from copy import deepcopy

    from test_deeplob_features import preset

    from hft.models.deeplob import _CompiledFeatureChunk
    from hft.models.training import _clip_grad_norm_float64_

    torch.manual_seed(43)
    baseline = (
        small_model(extra_feature_names=list(preset(version).extra_feature_names))
        .network.cuda()
        .train()
    )
    candidate = deepcopy(baseline).cuda().train()
    adapter = _CompiledFeatureChunk(candidate.extra_branch, mode, (2, 256, 112))
    raw = torch.randn(2, 800, 112, device="cuda")
    targets = torch.randn(2, 800, 2, device="cuda")
    old_tf32, old_cudnn_tf32 = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    states = [net.initial_state(2) for net in (baseline, candidate)]
    optimizers = [
        torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0)
        for net in (baseline, candidate)
    ]
    keys = tuple(candidate.state_dict())
    saved, next_state = adapter(raw[:, :256], candidate.extra_branch.initial_state(2))
    saved_copy, state_copy = saved.clone(), next_state.clone()
    candidate.extra_branch._features_chunk = adapter

    # Act / Assert
    try:
        for start in (0, 256, 512):
            outputs = []
            for i, net in enumerate((baseline, candidate)):
                optimizers[i].zero_grad(set_to_none=True)
                output, states[i] = net(raw[:, start : start + 256], states[i])
                loss = (output - targets[:, start : start + 256]).square().mean()
                loss.backward()
                _clip_grad_norm_float64_(net.parameters(), 1.0)
                outputs.append(output)
                states[i] = net.detach_state(states[i])
            torch.testing.assert_close(outputs[1], outputs[0], rtol=1e-4, atol=1e-5)
            for left, right in zip(candidate.parameters(), baseline.parameters(), strict=True):
                torch.testing.assert_close(left.grad, right.grad, rtol=1e-3, atol=1e-5)
            for optimizer in optimizers:
                optimizer.step()
            for left, right in zip(candidate.parameters(), baseline.parameters(), strict=True):
                torch.testing.assert_close(left, right, rtol=1e-3, atol=2e-6)
            for left, right in zip(states[1], states[0], strict=True):
                torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-5)
        tail, tail_state = candidate.extra_branch.features(raw[:, 768:], states[1][-3])
        reference, reference_state = adapter.raw(raw[:, 768:], states[1][-3])
        torch.testing.assert_close(tail, reference, rtol=0, atol=0)
        torch.testing.assert_close(tail_state, reference_state, rtol=0, atol=0)
        torch.testing.assert_close(saved, saved_copy, rtol=0, atol=0)
        torch.testing.assert_close(next_state, state_copy, rtol=0, atol=0)
        assert not adapter.disabled and adapter.compiled is not None
        assert tuple(candidate.state_dict()) == keys
    finally:
        del candidate.extra_branch._features_chunk
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_fit_scope_restores_network_and_never_retries_optimizer(monkeypatch):
    # Arrange
    from copy import deepcopy

    from hft.models import TrainingConfig, deeplob

    model = small_model(extra_feature_names=NAMES).network.cuda()
    # Use the production model scope while keeping this failure test to one chunk.
    owner = small_model(extra_feature_names=NAMES)
    owner.network = model
    config = TrainingConfig(batch_size=2, chunk_length=256, device="cuda")
    optimizer = torch.optim.AdamW(model.parameters())
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    calls = []
    initial_keys = tuple(model.state_dict())

    def training_step(network, batches, **kwargs):
        raw = torch.randn(2, 256, 112, device="cuda")
        output, state = network(raw, network.initial_state(2))
        calls.append(output.detach().clone())
        raise RuntimeError("test optimizer failed")

    monkeypatch.setattr(deeplob, "fit_recurrent_batch", training_step)

    # Act / Assert
    with pytest.raises(RuntimeError, match="test optimizer failed"):
        owner.fit_batch((object(), object()), optimizer=optimizer, training=config)
    assert len(calls) == 1
    assert not owner._feature_compile_failed
    assert "_features_chunk" not in vars(model.extra_branch)
    assert tuple(deepcopy(model).state_dict()) == initial_keys


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_failed_compile_is_disabled_until_next_fit(write_sequences, monkeypatch, caplog):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models import TrainingConfig

    model = small_model(extra_feature_names=NAMES)
    data = SequenceDataset(write_sequences())
    config = TrainingConfig(chunk_length=5000, device="cuda", log_every_sequences=0)
    attempts = []

    def fail(*args, **kwargs):
        attempts.append(True)
        raise RuntimeError("test compiler failure")

    monkeypatch.setattr(torch, "compile", fail)

    # Act
    with caplog.at_level(logging.WARNING):
        model.fit(data, training=config)
        first_attempts = len(attempts)
        model.fit(data.select([11]), training=config)

    # Assert
    assert first_attempts == 1 and len(attempts) == 2
    assert caplog.text.count("effective=off") == 2
    assert "_features_chunk" not in vars(model.network.extra_branch)
    assert model._feature_compiler is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_cache_reuses_full_shape_and_rebuilds_on_dtype_change(monkeypatch):
    # Arrange
    from hft.models import TrainingConfig, deeplob

    model = small_model(extra_feature_names=NAMES)
    model.network.cuda()
    config = TrainingConfig(batch_size=2, chunk_length=256, device="cuda")
    optimizer = torch.optim.AdamW(model.network.parameters())
    compilations = []

    def compile(function, **kwargs):
        compilations.append(kwargs["mode"])
        return function

    def training_step(network, batches, **kwargs):
        parameter = next(network.parameters())
        raw = torch.randn(len(batches), 256, 112, device="cuda", dtype=parameter.dtype)
        branch = network.extra_branch
        state = branch.initial_state(len(batches))
        actual = branch.features(raw, state)
        expected = type(branch)._features_chunk(branch, raw, state)
        for left, right in zip(actual, expected, strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        branch.features(raw[:, :3], state)
        return actual

    monkeypatch.setattr(torch, "compile", compile)
    monkeypatch.setattr(deeplob, "fit_recurrent_batch", training_step)

    # Act
    for batches in ((object(), object()), (object(), object()), (object(),)):
        model.fit_batch(batches, optimizer=optimizer, training=config)
    count_before_change = len(compilations)
    model.network.double()
    model.fit_batch((object(), object()), optimizer=optimizer, training=config)

    # Assert
    assert count_before_change == 1 and len(compilations) == 2
    assert "_features_chunk" not in vars(model.network.extra_branch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["compile", "compile_cuda_graphs"])
def test_cuda_real_fit_saves_checkpoint_and_exports_clean_network(
    write_sequences, tmp_path, caplog, mode
):
    # Arrange
    from test_deeplob_features import preset

    from hft.data import SequenceDataset
    from hft.models import TrainingConfig
    from hft.submission.export import export_deeplob

    data = SequenceDataset(write_sequences(ids=(11,)))
    model = small_model(
        extra_feature_names=list(preset("v4").extra_feature_names), feature_compile=mode
    )
    config = TrainingConfig(chunk_length=256, device="cuda", log_every_sequences=0)

    # Act
    with caplog.at_level(logging.INFO):
        model.fit(data, val_data=data, training=config, checkpoint_dir=tmp_path / "checkpoints")
    checkpoint = load_model(tmp_path / "checkpoints/batch-0000000001")
    row = next(iter(data)).features[0]
    prediction = model.create_predictor().predict_step(row)
    expected = checkpoint.create_predictor().predict_step(row)
    compiled_export = export_deeplob(model, tmp_path / "compiled.onnx")
    model.feature_compile = "off"
    eager_export = export_deeplob(model, tmp_path / "eager.onnx")

    # Assert
    assert checkpoint.feature_compile == mode
    assert f"effective={mode}" in caplog.text and "effective=off:" not in caplog.text
    assert set(
        v["step"].item() for v in checkpoint._resume_payload["optimizer"]["state"].values()
    ) == {79}
    assert "_features_chunk" not in vars(model.network.extra_branch)
    assert model._feature_compiler is None
    np.testing.assert_array_equal(prediction, expected)
    assert compiled_export.read_bytes() == eager_export.read_bytes()
