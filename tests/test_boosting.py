"""Contracts for causal A-192 boosting models."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

SCHEMA_HASH = "8b05e802a50e0db1148dddcd1e0d5d42a3e669250635278fcb301c87743d3d2c"


def fixed_feature_parameters(recipe):
    """Deterministic calibration independent of the feature implementation."""
    if recipe == "micro4-b-v1":
        return {
            "means": np.zeros((4, 22)).tolist(),
            "components": np.tile(np.eye(22, dtype=np.float32)[:4], (4, 1, 1)).tolist(),
            "event_scale": np.full(112, 0.3).tolist(),
        }
    return {
        "bocpd": {"median": [0.0] * 4, "scale": [0.2] * 4},
        **{
            key: {
                "mean": np.zeros((4, 11)).tolist(),
                "scale": np.ones((4, 11)).tolist(),
                "components": np.tile(np.eye(11)[:count], (4, 1, 1)).tolist(),
            }
            for key, count in (("price_pca", 4), ("volume_pca", 3))
        },
    }


@pytest.mark.parametrize("recipe,width", [("b252-v1", 252), ("micro4-b-v1", 732)])
def test_versioned_features_match_pinned_reference(recipe, width):
    # Arrange
    import boosting_reference as reference

    from hft.models import boosting

    values = np.random.default_rng(870).normal(size=(1200, 112)).astype(np.float32)
    params = fixed_feature_parameters(recipe)
    names = boosting.boosting_feature_names(recipe)
    if recipe == "b252-v1":
        expected = reference.b252(values, schema(), params)
    else:
        state = reference.State(
            [np.asarray(m, np.float32) for m in params["means"]],
            [np.asarray(c, np.float32) for c in params["components"]],
            np.asarray(params["event_scale"], np.float32),
        )
        expected = np.column_stack(
            (
                reference.f2(values),
                reference.pca_features(values, state),
                reference.event_features(values, state),
            )
        )

    # Act
    actual = boosting.BoostingFeatureState(recipe, names, params).transform(values)

    # Assert
    assert actual.shape == (1200, width)
    assert len(set(names)) == width
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("recipe", ["b252-v1", "micro4-b-v1"])
def test_versioned_features_causality_and_reset(recipe):
    # Arrange
    from hft.models import boosting

    values = np.random.default_rng(85).normal(size=(600, 112)).astype(np.float32)
    names, params = boosting.boosting_feature_names(recipe), fixed_feature_parameters(recipe)
    state = boosting.BoostingFeatureState(recipe, names, params)
    expected = state.transform(values)
    changed = values.copy()
    changed[280:] *= 10

    # Act
    state.reset()
    first = state.transform(values[:280])
    tail = state.transform(values[280:])
    state.reset()
    alternate = state.transform(changed)

    # Assert
    np.testing.assert_array_equal(np.vstack((first, tail)), expected)
    np.testing.assert_array_equal(alternate[:280], expected[:280])


@pytest.mark.parametrize("warmup", [0, 37, 600])
@pytest.mark.parametrize("strided", [False, True])
def test_micro4_batch_matches_steps_and_mixed_state(warmup, strided, monkeypatch):
    # Arrange: dense PCA also exercises rounding beyond identity components.
    from hft.models.boosting import BoostingFeatureState, boosting_feature_names

    rng = np.random.default_rng(123)
    parameters = fixed_feature_parameters("micro4-b-v1")
    parameters["means"] = rng.normal(size=(4, 22)).tolist()
    parameters["components"] = rng.normal(size=(4, 4, 22)).tolist()
    parameters["event_scale"] = rng.uniform(0.1, 2.0, size=112).tolist()
    names = boosting_feature_names("micro4-b-v1")
    reference = BoostingFeatureState("micro4-b-v1", names, parameters)
    actual = BoostingFeatureState("micro4-b-v1", names, parameters)
    values = rng.normal(size=(warmup + 1400, 112)).astype(np.float32)
    if strided:
        values = values[:, ::-1]
    for row in values[:warmup]:
        reference.update(row)
        actual.update(row)
    original_update = actual.update

    def forbidden_step(_):
        raise AssertionError("transform must not dispatch each row through update")

    monkeypatch.setattr(actual, "update", forbidden_step)
    retained = []
    start = warmup
    # Includes empty input, lag boundaries and multiple ring-buffer wraps.
    for size in (0, 1, 4, 16, 64, 513, 0, 691):
        part = values[start : start + size]
        expected = np.asarray([reference.update(row) for row in part], np.float32).reshape(-1, 732)

        # Act
        result = actual.transform(part)

        # Assert
        np.testing.assert_array_equal(result, expected)
        assert result.dtype == np.float32
        for key in (
            "history",
            "count",
            "event_age",
            "event_run",
            "event_count",
            "event_signed",
            "event_ema",
            "_micro4_buffer",
        ):
            if key == "_micro4_buffer" and not reference.count:
                continue
            np.testing.assert_array_equal(getattr(actual, key), getattr(reference, key))
        for horizon in (4, 16, 64):
            np.testing.assert_array_equal(actual.averages[horizon], reference.averages[horizon])
        for old, frozen in retained:
            np.testing.assert_array_equal(old, frozen)
        retained.append((result, result.copy()))
        start += size
        # Interleave a single step without resetting state.
        np.testing.assert_array_equal(
            original_update(values[start]), reference.update(values[start])
        )
        start += 1
    actual.reset()
    reference.reset()
    np.testing.assert_array_equal(
        actual.transform(values[:80]), np.stack([reference.update(r) for r in values[:80]])
    )


@pytest.mark.parametrize("fault", ["nan", "inf", "width", "rank"])
def test_micro4_batch_invalid_input_preserves_state(fault):
    # Arrange
    import copy

    from hft.models.boosting import BoostingFeatureState, boosting_feature_names

    state = BoostingFeatureState(
        "micro4-b-v1",
        boosting_feature_names("micro4-b-v1"),
        fixed_feature_parameters("micro4-b-v1"),
    )
    state.update(np.ones(112, np.float32))
    before = copy.deepcopy(state.__dict__)
    values = np.ones((20, 112), np.float32)
    if fault in ("nan", "inf"):
        values[-1, 0] = np.nan if fault == "nan" else np.inf
    elif fault == "width":
        values = values[:, :-1]
    else:
        values = values[0]

    # Act / Assert
    with pytest.raises(ValueError):
        state.transform(values)
    for key in (
        "history",
        "count",
        "event_age",
        "event_run",
        "event_count",
        "event_signed",
        "event_ema",
    ):
        np.testing.assert_array_equal(getattr(state, key), before[key])
    for horizon in (4, 16, 64):
        np.testing.assert_array_equal(state.averages[horizon], before["averages"][horizon])


def test_micro4_batch_overflow_preserves_stepper_failure_state():
    # Arrange: finite raw rows overflow the derived group statistics.
    from hft.models.boosting import BoostingFeatureState, boosting_feature_names

    names = boosting_feature_names("micro4-b-v1")
    parameters = fixed_feature_parameters("micro4-b-v1")
    reference = BoostingFeatureState("micro4-b-v1", names, parameters)
    actual = BoostingFeatureState("micro4-b-v1", names, parameters)
    values = np.zeros((4, 112), np.float32)
    values[2] = np.finfo(np.float32).max
    values[3] = -np.finfo(np.float32).max

    # Act
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="nonfinite generated"):
            for row in values:
                reference.update(row)
        with pytest.raises(ValueError, match="nonfinite generated"):
            actual.transform(values)

    # Assert: stop at the same failed row, including its partial statistics.
    for key in (
        "history",
        "count",
        "event_age",
        "event_run",
        "event_count",
        "event_signed",
        "event_ema",
        "_micro4_buffer",
    ):
        np.testing.assert_array_equal(getattr(actual, key), getattr(reference, key))
    for horizon in (4, 16, 64):
        np.testing.assert_array_equal(actual.averages[horizon], reference.averages[horizon])


@pytest.mark.parametrize("recipe", ["b252-v1", "micro4-b-v1"])
def test_versioned_features_constant_and_window_boundaries(recipe):
    # Arrange
    from hft.models import boosting

    names, params = boosting.boosting_feature_names(recipe), fixed_feature_parameters(recipe)
    state = boosting.BoostingFeatureState(recipe, names, params)

    # Act
    actual = state.transform(np.ones((1200, 112), np.float32))

    # Assert
    assert np.isfinite(actual).all()
    assert state.history.shape[0] <= 512


def test_b252_detrend_preserves_archived_prefix_arithmetic():
    # Arrange
    import boosting_reference as reference

    from hft.models.boosting import BoostingFeatureState, boosting_feature_names

    raw = np.full((3000, 112), np.float32(0.12345))
    expected = reference.transform_detrend(raw)
    state = BoostingFeatureState(
        "b252-v1", boosting_feature_names("b252-v1"), fixed_feature_parameters("b252-v1")
    )

    # Act
    actual = state.transform(raw)[:, 208:212]

    # Assert
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


def test_b252_lead_rounds_candidates_before_selecting_lag():
    # Arrange
    import boosting_reference as reference

    from hft.models.boosting import BoostingFeatureState, boosting_feature_names

    t = np.arange(1200, dtype=np.float32)
    raw = np.repeat((np.float32(0.12345) * t * t)[:, None], 112, axis=1)
    expected = reference.transform_lead(raw)
    state = BoostingFeatureState(
        "b252-v1", boosting_feature_names("b252-v1"), fixed_feature_parameters("b252-v1")
    )

    # Act
    actual = state.transform(raw)[:, 200:208]

    # Assert
    np.testing.assert_array_equal(actual[:, [1, 5]], expected[:, [1, 5]])
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("recipe", ["b252-v1", "micro4-b-v1"])
def test_calibration_matches_pinned_reference(recipe):
    # Arrange
    from types import SimpleNamespace

    import boosting_reference as ref

    from hft.models import boosting

    values = np.random.default_rng(22).normal(size=(2, 600, 112)).astype(np.float32)
    source = [SimpleNamespace(features=v) for v in values]
    steps = np.linspace(99, 599, 32, dtype=np.int64)

    # Act
    params = boosting.fit_boosting_features(
        recipe, source, steps, {"max_train_batches": 2, "rows_per_batch": 32}
    )

    # Assert
    if recipe == "micro4-b-v1":
        expected = ref.fit_state([v[steps] for v in values]).serializable()
        for key in expected:
            np.testing.assert_allclose(params[key], expected[key], atol=1e-6)
    else:
        expected = ref.fit_bocpd(list(values), ref.B_PRICE_GROUPS)
        np.testing.assert_allclose(params["bocpd"]["median"], expected.median)
        np.testing.assert_allclose(params["bocpd"]["scale"], expected.scale)
        for key, groups, count in (
            ("price_pca", ref.B_PRICE_GROUPS, 4),
            ("volume_pca", ref.B_VOLUME_GROUPS, 3),
        ):
            pca = ref._fit_group_pca([v[steps] for v in values], groups, count)
            for field, value in pca.serializable().items():
                np.testing.assert_allclose(params[key][field], value, atol=1e-6)


def test_recipe_rejects_modified_frozen_base(monkeypatch):
    # Arrange
    from hft.models.boosting import boosting_feature_names

    names = schema()
    names[0], names[1] = names[1], names[0]
    config = OmegaConf.create({"feature_names": names})
    monkeypatch.setattr(OmegaConf, "load", lambda _: config)

    # Act / Assert
    with pytest.raises(ValueError, match="frozen"):
        boosting_feature_names("b252-v1")


@pytest.mark.parametrize("recipe", ["b252-v1", "micro4-b-v1"])
def test_versioned_state_rejects_reordered_names(recipe):
    # Arrange
    from hft.models.boosting import BoostingFeatureState, boosting_feature_names

    names = list(boosting_feature_names(recipe))
    names[-1], names[-2] = names[-2], names[-1]

    # Act / Assert
    with pytest.raises(ValueError, match="schema"):
        BoostingFeatureState(recipe, names, fixed_feature_parameters(recipe))


@pytest.mark.parametrize("recipe", ["b252-v1", "micro4-b-v1"])
def test_boosting_v2_v3_hydra_composition(recipe):
    # Arrange
    from hydra import compose, initialize_config_module
    from hydra.utils import instantiate

    version = "v2" if recipe == "b252-v1" else "v3"

    # Act
    with initialize_config_module(config_module="hft.configs", version_base=None):
        cfg = compose(
            config_name="workflow",
            overrides=[
                "~models/gru@model",
                f"+models/boosting@model={version}",
                "training=boosting",
            ],
        )
        model = instantiate(cfg.model)

    # Assert
    assert model.feature_recipe == recipe
    assert len(model.feature_names) == (252 if version == "v2" else 732)
    if version == "v3":
        assert model.tree_parameters["max_depth"] == 6
        assert model.tree_parameters["subsample"] == 0.8


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
@pytest.mark.parametrize("recipe", ["b252-v1", "micro4-b-v1"])
def test_new_boosting_artifact_roundtrip(write_sequences, tmp_path, recipe):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models import load_model
    from hft.models.boosting import BoostingTrainingConfig, XGBoostModel

    data = SequenceDataset(write_sequences(ids=(11,), change=varying_columns))
    model = XGBoostModel(feature_recipe=recipe, max_depth=2, min_child_weight=1, gamma=0)
    model.fit(data, training=BoostingTrainingConfig(device="cpu", rounds=2, rows_per_batch=32))

    # Act
    model.save(tmp_path / "artifact")
    loaded = load_model(tmp_path / "artifact")
    probe = next(iter(data)).features[:600]
    before = model.create_feature_state().transform(probe)
    after = loaded.create_feature_state().transform(probe)

    # Assert
    assert loaded.feature_recipe == recipe
    assert loaded.feature_parameters == model.feature_parameters
    np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(
        model.booster.inplace_predict(before), loaded.booster.inplace_predict(after)
    )
    a, b = loaded.create_predictor(), loaded.create_predictor()
    a.predict_step(probe[0])
    assert b.state.count == 0
    metadata_path = tmp_path / "artifact/metadata.yaml"
    original = OmegaConf.to_container(OmegaConf.load(metadata_path), resolve=True)
    assert original["format_version"] == 6
    for fault in ("hash", "shape", "nan", "negative_scale", "recipe"):
        import copy

        metadata = copy.deepcopy(original)
        if fault == "hash":
            metadata["feature_parameters_sha256"] = "bad"
        elif fault == "recipe":
            metadata["feature_recipe"] = "unknown"
        else:
            params = metadata["feature_parameters"]
            if fault == "shape":
                params["components" if recipe == "micro4-b-v1" else "bocpd"] = []
            elif recipe == "micro4-b-v1":
                params["event_scale"][0] = float("nan") if fault == "nan" else -1.0
            else:
                params["bocpd"]["scale"][0] = float("nan") if fault == "nan" else -1.0
        OmegaConf.save(OmegaConf.create(metadata), metadata_path)
        with pytest.raises(ValueError):
            load_model(tmp_path / "artifact")
    OmegaConf.save(OmegaConf.create(original), metadata_path)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
@pytest.mark.parametrize("recipe,version", [("b252-v1", "v2"), ("micro4-b-v1", "v3")])
def test_new_boosting_isolated_submission(write_sequences, tmp_path, recipe, version):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models.artifacts import register_model
    from hft.models.boosting import BoostingTrainingConfig, XGBoostModel
    from hft.submission.builder import build_submission

    model = XGBoostModel(feature_recipe=recipe, max_depth=2, min_child_weight=1, gamma=0)
    model.fit(
        SequenceDataset(write_sequences(ids=(11,), change=varying_columns)),
        training=BoostingTrainingConfig(device="cpu", rounds=2, rows_per_batch=32),
    )
    model.save(tmp_path / "artifact")

    # Act
    report = build_submission(tmp_path / "artifact", tmp_path / "model.zip", project_root=tmp_path)
    register_model(
        tmp_path / "registry",
        tmp_path / "model.zip",
        instance_id=f"boosting-{version}-test",
        model_ref=f"models/boosting/{version}",
        author="test",
        evaluation=dict(
            evaluation_id="local-001",
            source="local",
            score=0.1,
            protocol="fixture",
            dataset="fixture",
            environment="CPU",
        ),
    )

    # Assert
    assert report["isolated_check"]
    assert report["max_absolute_error"] < 1e-5
    assert report["size_bytes"] < 20_000_000

    # Deployment parameters must be checked by both registry and actual runtime.
    import zipfile

    with zipfile.ZipFile(tmp_path / "model.zip") as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    metadata = json.loads(contents["deployment.json"])
    metadata["feature_parameters_sha256"] = "invalid"
    contents["deployment.json"] = json.dumps(metadata).encode()
    with zipfile.ZipFile(tmp_path / "bad.zip", "w") as archive:
        for name, content in contents.items():
            archive.writestr(name, content)
    with pytest.raises(ValueError):
        register_model(
            tmp_path / "registry",
            tmp_path / "bad.zip",
            instance_id="bad",
            model_ref=f"models/boosting/{version}",
            author="test",
            evaluation=dict(
                evaluation_id="local-001",
                source="local",
                score=0.1,
                protocol="fixture",
                dataset="fixture",
                environment="CPU",
            ),
        )
    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()
    for name, content in contents.items():
        (runtime_root / name).write_bytes(content)
    namespace = {"__file__": str(runtime_root / "solution.py")}
    exec(compile(contents["solution.py"], "solution.py", "exec"), namespace)
    with pytest.raises(ValueError, match="parameter hash"):
        namespace["PredictionModel"]()


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
@pytest.mark.parametrize("recipe", ["b252-v1", "micro4-b-v1"])
def test_new_versions_cuda_smoke(write_sequences, recipe):
    # Arrange
    import ctypes

    from hft.data import SequenceDataset
    from hft.models.boosting import BoostingTrainingConfig, XGBoostModel

    try:
        driver = ctypes.CDLL("libcuda.so.1")
        if driver.cuInit(0) != 0:
            pytest.skip("CUDA unavailable")
    except OSError:
        pytest.skip("CUDA unavailable")
    data = SequenceDataset(write_sequences(ids=(11,), change=varying_columns))
    model = XGBoostModel(feature_recipe=recipe, max_depth=2, min_child_weight=1, gamma=0)

    # Act
    model.fit(data, training=BoostingTrainingConfig(device="cuda", rounds=2, rows_per_batch=32))

    # Assert
    assert model.training_state["actual_device"].startswith("cuda")
    assert "grow_gpu_hist" in model.booster.save_config()


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
@pytest.mark.parametrize("recipe", ["b252-v1", "micro4-b-v1"])
def test_fit_calibration_lifecycle_and_total_time(write_sequences, recipe, monkeypatch):
    # Arrange
    import copy
    import time

    from hft.data import SequenceDataset
    from hft.models import boosting

    limit = 1 if recipe == "b252-v1" else 2
    config = boosting.BoostingTrainingConfig(
        device="cpu", rounds=1, rows_per_batch=16, max_train_batches=limit
    )
    model = boosting.XGBoostModel(
        feature_recipe=recipe,
        max_depth=1,
        min_child_weight=1,
        gamma=0,
        feature_calibration=(
            {"max_train_batches": 1, "rows_per_batch": 16} if recipe == "micro4-b-v1" else None
        ),
    )
    train = SequenceDataset(
        write_sequences("first.parquet", ids=(11, 22, 33), change=varying_columns)
    )
    selected = train.sample(limit, seed=42).sequence_ids
    calibrated = selected[0]
    valid = SequenceDataset(
        write_sequences("valid-first.parquet", ids=(99,), change=varying_columns)
    )
    real_clock, real_fit = time.perf_counter, boosting.fit_boosting_features
    clock_offset = [0.0]

    def timed_calibration(*args, **kwargs):
        result = real_fit(*args, **kwargs)
        clock_offset[0] += 30.0
        return result

    monkeypatch.setattr(time, "perf_counter", lambda: real_clock() + clock_offset[0])
    monkeypatch.setattr(boosting, "fit_boosting_features", timed_calibration)

    # Act
    model.fit(train, val_data=valid, training=config)
    original = copy.deepcopy(model.feature_parameters)
    initial_hash = boosting._parameter_hash(original)

    # Assert
    assert model.training_state["fit_seconds"] >= 30
    assert model.history[0]["elapsed_seconds"] >= 30

    # Arrange: change validation, excluded train and MICRO4 batches above calibration limit.
    def changed_excluded(columns):
        varying_columns(columns)
        if columns["seq_ix"][0] != calibrated:
            for name in model.feature_columns:
                columns[name] = columns[name] + 10

    def changed_all(columns):
        varying_columns(columns)
        for name in model.feature_columns:
            columns[name] = columns[name] + 20

    changed_train = SequenceDataset(
        write_sequences("second.parquet", ids=(11, 22, 33), change=changed_excluded)
    )
    changed_valid = SequenceDataset(
        write_sequences("valid-second.parquet", ids=(99,), change=changed_all)
    )

    # Act
    model.fit(changed_train, val_data=changed_valid, training=config)
    unchanged_hash = boosting._parameter_hash(model.feature_parameters)
    predictor = model.create_predictor()
    new_train = SequenceDataset(
        write_sequences("third.parquet", ids=(11, 22, 33), change=changed_all)
    )
    model.fit(new_train, training=config)

    # Assert
    assert unchanged_hash == initial_hash
    assert boosting._parameter_hash(model.feature_parameters) != initial_hash
    assert predictor.state.parameters == original


def schema():
    return list(
        OmegaConf.load(
            Path(__file__).parents[1] / "src/hft/configs/models/boosting/v1.yaml"
        ).feature_names
    )


def test_a192_schema_is_frozen():
    # Arrange
    from hft.models.boosting import A192FeatureState

    # Act
    names = schema()
    state = A192FeatureState(names)
    # Assert
    assert len(names) == len(set(names)) == 192
    assert (
        hashlib.sha256(json.dumps(names, separators=(",", ":")).encode()).hexdigest() == SCHEMA_HASH
    )
    assert state.update(np.zeros(112, np.float32)).shape == (192,)
    assert sum(n.startswith("p_ema_") for n in names) == 31
    assert sum(n.startswith("vt_ema_") for n in names) == 51
    assert sum(n.startswith("vt_delta_") for n in names) == 12


def test_feature_step_chunk_batch_exact():
    # Arrange
    from hft.models.boosting import A192FeatureState

    values = np.random.default_rng(42).normal(size=(240, 112)).astype(np.float32)
    names = ["i0_p0", "p_ema_4_i0_p0", "vt_ema_16_i0_v0", "vt_delta_4_i0_v0"]
    # Act
    full = A192FeatureState(names).transform(values)
    step = np.stack([A192FeatureState(names).update(values[0])])
    state = A192FeatureState(names)
    sequential = np.stack([state.update(row) for row in values])
    state.reset()
    chunks = np.concatenate(
        [state.transform(values[:13]), state.transform(values[13:99]), state.transform(values[99:])]
    )
    # Assert
    np.testing.assert_array_equal(full, sequential)
    np.testing.assert_array_equal(full, chunks)
    np.testing.assert_array_equal(step[0], full[0])
    assert full.dtype == np.float32
    np.testing.assert_array_equal(full[:, 0], values[:, 0])


def test_feature_future_changes_do_not_affect_prefix():
    # Arrange
    from hft.models.boosting import A192FeatureState

    values = np.random.default_rng(11).normal(size=(150, 112)).astype(np.float32)
    changed = values.copy()
    changed[80:] *= -7
    # Act
    first = A192FeatureState(schema()).transform(values)
    second = A192FeatureState(schema()).transform(changed)
    # Assert
    np.testing.assert_array_equal(first[:80], second[:80])


def test_feature_reset_and_warmup():
    # Arrange
    from hft.models.boosting import A192FeatureState
    from hft.utils import FEATURE_COLUMNS

    names = ["p_ema_4_i0_p0", "vt_delta_4_i0_v0"]
    values = np.zeros((120, 112), np.float32)
    values[:, 0] = np.arange(120, dtype=np.float32)
    values[:, FEATURE_COLUMNS.index("i0_v0")] = np.arange(120, dtype=np.float32)
    state = A192FeatureState(names)
    # Act
    first = state.transform(values)
    state.reset()
    second = state.transform(values)
    # Assert
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[:4, 1], np.zeros(4, np.float32))
    np.testing.assert_array_equal(first[4:, 1], np.full(116, 4, np.float32))
    expected = np.float32(0)
    for row in range(120):
        expected = np.float32(0.4) * np.float32(row > 0) + np.float32(0.6) * expected
        assert first[row, 0] == expected


@pytest.mark.parametrize("names", [[], ["wrong"], ["i0_p0", "i0_p0"], ["p_ema_4_i0_v0"]])
def test_invalid_feature_schema(names):
    # Arrange
    from hft.models.boosting import A192FeatureState

    # Act / Assert
    with pytest.raises(ValueError):
        A192FeatureState(names)


@pytest.mark.parametrize(
    "field,value",
    [
        ("rounds", 0),
        ("rounds", True),
        ("rounds", 1.5),
        ("rows_per_batch", 19902),
        ("rows_per_batch", "1024"),
        ("max_train_batches", False),
        ("device", "auto"),
        ("seed", -1),
        ("learning_rate", float("nan")),
        ("early_stopping_rounds", 0),
        ("threads", 0),
        ("epochs", 1),
    ],
)
def test_invalid_boosting_training_config(field, value):
    # Arrange
    from hft.models.boosting import BoostingTrainingConfig

    # Act / Assert
    with pytest.raises((ValueError, TypeError)):
        BoostingTrainingConfig.from_config({field: value})


def test_boosting_training_config_defaults():
    # Arrange
    from hft.models.boosting import BoostingTrainingConfig

    # Act
    config = BoostingTrainingConfig()
    unlimited = BoostingTrainingConfig(rows_per_batch=None, max_train_batches=None)
    # Assert
    assert (config.device, config.max_train_batches, config.rows_per_batch, config.rounds) == (
        "cuda",
        512,
        1024,
        300,
    )
    assert config.early_stopping_rounds is None
    assert unlimited.rows_per_batch is unlimited.max_train_batches is None


def varying_columns(columns):
    t = np.arange(20000, dtype=np.float32)
    u = np.sin(t / 31).astype(np.float32)
    columns["i0_p3"] = u
    columns["i0_v4"] = np.cos(t / 17).astype(np.float32)
    columns["t0"] = (u > 0).astype(np.float32) * 1.2 - 0.6
    columns["t1"] = u * 0.7


def tiny_model():
    from hft.models.boosting import XGBoostModel

    return XGBoostModel(
        feature_names=schema(),
        max_depth=2,
        min_child_weight=1,
        subsample=1.0,
        colsample_bytree=1.0,
        gamma=0.0,
    )


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
def test_boosting_fit_has_two_outputs(write_sequences):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models.boosting import BoostingTrainingConfig

    data = SequenceDataset(write_sequences(change=varying_columns))
    model = tiny_model()
    config = BoostingTrainingConfig(device="cpu", rounds=4, rows_per_batch=64, max_train_batches=1)
    # Act
    model.fit(data, training=config)
    outputs = list(model.predict(data))
    predictor = model.create_predictor()
    batch = next(iter(data))
    expected = np.stack([predictor.predict_step(row) for row in batch.features])
    # Assert
    assert len(outputs) == 2 and outputs[0].predictions.shape == (20000, 2)
    np.testing.assert_allclose(outputs[0].predictions, expected, rtol=0, atol=0)
    assert model.booster.num_features() == 192
    assert model.trained_rounds == model.best_round == 4
    assert model.training_state["train_rows"] == 64
    assert len(model.history) == 4
    assert np.std(expected[:, 0]) > 0


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
def test_training_selection_is_frozen(write_sequences):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models.boosting import BoostingTrainingConfig

    data = SequenceDataset(write_sequences(ids=(11, 22, 33), change=varying_columns))
    cfg = BoostingTrainingConfig(device="cpu", rounds=2, rows_per_batch=16, max_train_batches=2)
    a, b = tiny_model(), tiny_model()
    # Act
    a.fit(data, training=cfg)
    b.fit(tuple(data), training=cfg)
    # Assert
    assert a.training_state["train_seq_ids"] == b.training_state["train_seq_ids"]
    assert a.training_state["train_steps"] == np.linspace(99, 19999, 16, dtype=np.int64).tolist()
    np.testing.assert_array_equal(
        next(a.predict(data)).predictions, next(b.predict(data)).predictions
    )


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
def test_one_shot_source_rejected(write_sequences):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models.boosting import BoostingTrainingConfig

    data = iter(SequenceDataset(write_sequences()))
    # Act / Assert
    with pytest.raises(ValueError, match="re-iterable"):
        tiny_model().fit(data, training=BoostingTrainingConfig(device="cpu"))


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
def test_invalid_train_val_overlap(write_sequences):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models.boosting import BoostingTrainingConfig

    data = SequenceDataset(write_sequences())
    # Act / Assert
    with pytest.raises(ValueError, match="overlap"):
        tiny_model().fit(data, val_data=data, training=BoostingTrainingConfig(device="cpu"))


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
def test_boosting_early_stopping_and_full_evaluation(write_sequences):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models.boosting import BoostingTrainingConfig

    train = SequenceDataset(
        write_sequences(name="train.parquet", ids=(11,), change=varying_columns)
    )
    valid = SequenceDataset(
        write_sequences(name="valid.parquet", ids=(99,), change=varying_columns)
    )
    cfg = BoostingTrainingConfig(device="cpu", rounds=4, rows_per_batch=64, early_stopping_rounds=2)
    model = tiny_model()
    # Act
    model.fit(train, val_data=valid, training=cfg)
    # Assert
    assert 1 <= model.best_round <= model.trained_rounds <= 4
    assert model.validation_report["blocks"] == 1
    assert model.validation_report["scoring_policy"] == "official"
    assert model.training_state["monitor_seq_ids"] == [99]
    assert "global_wp" in model.history[0]
    assert model.validation_report["weighted_pearson"] == pytest.approx(
        model.history[model.best_round - 1]["global_wp"], abs=1e-12
    )


@pytest.mark.parametrize("fault", ["absent", "unscored", "empty"])
@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
def test_early_stopping_requires_scored_validation(write_sequences, fault):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models.boosting import BoostingTrainingConfig

    train = SequenceDataset(write_sequences(name="train.parquet", ids=(11,)))
    valid = (
        None
        if fault == "absent"
        else SequenceDataset(
            write_sequences(
                name="valid.parquet",
                ids=(22,),
                scored=fault != "unscored",
                change=(lambda c: c["is_scored"].fill(False)) if fault == "empty" else None,
            )
        )
    )
    # Act / Assert
    with pytest.raises(ValueError, match="scored|validation"):
        tiny_model().fit(
            train,
            val_data=valid,
            training=BoostingTrainingConfig(
                device="cpu", rounds=2, rows_per_batch=16, early_stopping_rounds=1
            ),
        )


def test_transform_precedes_row_selection(write_sequences):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models.boosting import A192FeatureState

    data = SequenceDataset(write_sequences(ids=(11,), change=varying_columns))
    model = tiny_model()
    # Act
    x, y, steps = model._matrix(data, 16)
    batch = next(iter(data))
    expected = A192FeatureState(schema()).transform(batch.features)
    # Assert
    np.testing.assert_array_equal(x, expected[steps])
    np.testing.assert_array_equal(y, batch.targets[steps])


def test_boosting_hydra_composition():
    # Arrange
    from hydra.utils import instantiate

    from hft.configuration import compose_notebook_config

    root = Path(__file__).parents[1]
    # Act
    cfg = compose_notebook_config(
        root / "src/hft/configs",
        "workflow",
        project_root=root,
        overrides=["training=boosting", "~models/gru@model", "+models/boosting@model=v1"],
    )
    model = instantiate(cfg.model)
    # Assert
    assert model.model_kind == "boosting" and model.input_size == 112
    assert len(model.feature_names) == 192 and cfg.training.device == "cuda"
    assert "epochs" not in cfg.training


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
def test_cuda_boosting_uses_gpu(write_sequences):
    # Arrange
    import ctypes

    from hft.data import SequenceDataset
    from hft.models.boosting import BoostingTrainingConfig

    try:
        driver = ctypes.CDLL("libcuda.so.1")
        if driver.cuInit(0) != 0:
            pytest.skip("CUDA unavailable")
    except OSError:
        pytest.skip("CUDA unavailable")
    data = SequenceDataset(write_sequences(ids=(11,), change=varying_columns))
    model = tiny_model()
    # Act
    model.fit(data, training=BoostingTrainingConfig(device="cuda", rounds=3, rows_per_batch=128))
    # Assert
    assert model.training_state["actual_device"].startswith("cuda")
    assert "grow_gpu_hist" in model.booster.save_config()
    assert next(model.predict(data)).predictions.shape == (20000, 2)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
def test_boosting_artifact_roundtrip_and_checkpoint(write_sequences, tmp_path):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models import load_model
    from hft.models.boosting import BoostingTrainingConfig

    data = SequenceDataset(write_sequences(ids=(11,), change=varying_columns))
    model = tiny_model()
    model.fit(data, training=BoostingTrainingConfig(device="cpu", rounds=3, rows_per_batch=64))
    path = tmp_path / "artifact"
    # Act
    model.save(path)
    loaded = load_model(path)
    # Assert
    assert {p.name for p in path.iterdir()} == {"metadata.yaml", "weights.json"}
    assert loaded.best_round == 3 and loaded.model_kind == "boosting"
    np.testing.assert_array_equal(
        next(model.predict(data)).predictions, next(loaded.predict(data)).predictions
    )
    with pytest.raises(ValueError, match="loaded"):
        loaded.fit(data, training=BoostingTrainingConfig(device="cpu"))
    with pytest.raises(FileExistsError):
        model.save(path)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
@pytest.mark.parametrize("fault", ["hash", "targets", "width", "rounds", "engine", "nan"])
def test_boosting_artifact_rejects_corruption(write_sequences, tmp_path, fault):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models import load_model
    from hft.models.boosting import BoostingTrainingConfig

    model = tiny_model()
    model.fit(
        SequenceDataset(write_sequences(ids=(11,), change=varying_columns)),
        training=BoostingTrainingConfig(device="cpu", rounds=2, rows_per_batch=32),
    )
    path = tmp_path / "artifact"
    model.save(path)
    metadata = OmegaConf.to_container(OmegaConf.load(path / "metadata.yaml"))
    if fault == "hash":
        metadata["feature_schema_sha256"] = "0" * 64
    if fault == "targets":
        metadata["target_columns"] = ["t1", "t0"]
    if fault == "width":
        metadata["input_schema"]["input_size"] = 192
    if fault == "rounds":
        metadata["best_round"] = 100
    if fault == "engine":
        metadata["engine"] = "wrong"
    if fault == "nan":
        metadata["architecture"]["gamma"] = float("nan")
    OmegaConf.save(OmegaConf.create(metadata), path / "metadata.yaml")
    # Act / Assert
    with pytest.raises(ValueError):
        load_model(path)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
def test_boosting_registry_and_final_checkpoint(write_sequences, tmp_path):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models import GRUModel, load_model
    from hft.models.artifacts import read_registry, register_model
    from hft.models.boosting import BoostingTrainingConfig

    data = SequenceDataset(write_sequences(ids=(11,), change=varying_columns))
    model = tiny_model()
    model.fit(
        data,
        training=BoostingTrainingConfig(device="cpu", rounds=2, rows_per_batch=32),
        checkpoint_dir=tmp_path / "checkpoints",
    )
    source = tmp_path / "source"
    model.save(source)
    root = tmp_path / "registry"
    evaluation = dict(
        evaluation_id="local-001",
        source="local",
        score=0.1,
        protocol="fixture",
        dataset="fixture",
        environment="CPU",
    )
    # Act
    register_model(
        root,
        source,
        instance_id="boosting-v1-fixture",
        model_ref="models/boosting/v1",
        author="test",
        evaluation=evaluation,
    )
    gru = GRUModel(hidden_size=2, num_layers=1)
    gru.fitted = True
    gru.save(tmp_path / "gru")
    register_model(
        root,
        tmp_path / "gru",
        instance_id="gru-fixture",
        model_ref="models/gru/v1",
        author="test",
        evaluation=evaluation,
    )
    records = read_registry(root)
    # Assert
    assert len(records) == 2
    assert load_model(tmp_path / "checkpoints/round-000002").trained_rounds == 2
    assert any(r["registry"].get("artifact_type") == "xgboost" for r in records)
    assert (root / "models/boosting-v1-fixture/weights.json").exists()


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
def test_cuda_request_never_falls_back(write_sequences, monkeypatch):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models.boosting import BoostingTrainingConfig

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    model = tiny_model()
    # Act / Assert
    with pytest.raises(ValueError, match="CUDA"):
        model.fit(
            SequenceDataset(write_sequences(ids=(11,))),
            training=BoostingTrainingConfig(device="cuda", rounds=1, rows_per_batch=16),
        )


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
@pytest.mark.parametrize("version", ["v1", "v2", "v3"])
def test_boosting_workflow_train_validate(write_sequences, tmp_path, version):
    # Arrange
    from hft.configuration import compose_notebook_config
    from hft.models import load_model
    from hft.scripts.workflows import evaluate_from_config, train_from_config

    train = write_sequences(name="train.parquet", ids=(11,), change=varying_columns)
    valid = write_sequences(name="valid.parquet", ids=(99,), change=varying_columns)
    cfg = compose_notebook_config(
        Path(__file__).parents[1] / "src/hft/configs",
        "workflow",
        project_root=tmp_path,
        overrides=[
            "training=boosting",
            "~models/gru@model",
            f"+models/boosting@model={version}",
            "training.device=cpu",
            "training.rounds=3",
            "training.rows_per_batch=32",
        ],
    )
    cfg.data.train, cfg.data.valid = train.name, valid.name
    cfg.outputs.artifact, cfg.outputs.report, cfg.outputs.checkpoints = (
        "artifact",
        "report.json",
        "checkpoints",
    )
    # Act
    artifact = train_from_config(cfg)
    report = evaluate_from_config(cfg, validation_only=True)
    # Assert
    assert load_model(artifact).trained_rounds == 3
    assert report["blocks"] == 1 and report["scoring_policy"] == "official"
    assert (tmp_path / "checkpoints/round-000003/weights.json").exists()


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_boosting_onnx_vector_leaves_and_thresholds(write_sequences, tmp_path, device):
    # Arrange
    import onnxruntime as ort

    from hft.data import SequenceDataset
    from hft.models.boosting import BoostingTrainingConfig
    from hft.submission.export import export_boosting

    model = tiny_model()
    data = SequenceDataset(write_sequences(ids=(11,), change=varying_columns))
    model.fit(data, training=BoostingTrainingConfig(device=device, rounds=4, rows_per_batch=256))
    model.best_round = 2
    native = model.booster.copy()
    native.set_param({"device": "cpu", "nthread": 1})
    inputs = np.random.default_rng(42).normal(size=(80, 192)).astype(np.float32)
    raw = json.loads(model.booster.save_raw(raw_format="json"))
    for tree in raw["learner"]["gradient_booster"]["model"]["trees"][: model.best_round]:
        for index, left in enumerate(tree["left_children"]):
            if left >= 0:
                feature = tree["split_indices"][index]
                value = np.float32(tree["split_conditions"][index])
                inputs[:3, feature] = [
                    np.nextafter(value, np.float32(-np.inf)),
                    value,
                    np.nextafter(value, np.float32(np.inf)),
                ]
    # Act
    path = export_boosting(model, tmp_path / "model.onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    actual = session.run(None, {"features": inputs})[0]
    expected = native.inplace_predict(inputs, iteration_range=(0, 2))
    # Assert
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
    assert actual.shape == (80, 2)
    assert any(
        len(set(t["left_children"])) > 1
        for t in raw["learner"]["gradient_booster"]["model"]["trees"]
    )


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
def test_boosting_isolated_submission_and_registry(write_sequences, tmp_path):
    # Arrange
    import zipfile

    from hft.data import SequenceDataset
    from hft.models.artifacts import read_registry, register_model
    from hft.models.boosting import BoostingTrainingConfig
    from hft.submission.builder import build_submission

    model = tiny_model()
    model.fit(
        SequenceDataset(write_sequences(ids=(11,), change=varying_columns)),
        training=BoostingTrainingConfig(device="cpu", rounds=3, rows_per_batch=64),
    )
    model.save(tmp_path / "artifact")
    # Act
    report = build_submission(tmp_path / "artifact", tmp_path / "model.zip", project_root=tmp_path)
    evaluation = dict(
        evaluation_id="local-001",
        source="local",
        score=0.1,
        protocol="fixture",
        dataset="fixture",
        environment="CPU",
    )
    register_model(
        tmp_path / "registry",
        tmp_path / "model.zip",
        instance_id="boosting-zip",
        model_ref="models/boosting/v1",
        author="test",
        evaluation=evaluation,
    )
    # Assert
    assert report["isolated_check"] and report["max_absolute_error"] < 1e-5
    assert report["probe_steps"] == 80000
    with zipfile.ZipFile(tmp_path / "model.zip") as archive:
        code = archive.read("solution.py").decode()
        assert "class A192FeatureState" in code
        assert set(archive.namelist()) == {"solution.py", "model.onnx", "deployment.json"}
        assert "import xgboost" not in code and "import torch" not in code
    assert len(read_registry(tmp_path / "registry")) == 1


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
def test_early_stopping_keeps_improvements_below_six_decimal_places(write_sequences, monkeypatch):
    # Arrange
    from hft import utils
    from hft.data import SequenceDataset
    from hft.models.boosting import BoostingTrainingConfig

    train = SequenceDataset(
        write_sequences(name="train.parquet", ids=(11,), change=varying_columns)
    )
    valid = SequenceDataset(
        write_sequences(name="valid.parquet", ids=(99,), change=varying_columns)
    )
    counter = iter(range(20))
    monkeypatch.setattr(utils, "weighted_pearson", lambda y, p: 0.5 + next(counter) * 1e-9)
    model = tiny_model()
    # Act
    model.fit(
        train,
        val_data=valid,
        training=BoostingTrainingConfig(
            device="cpu", rounds=5, rows_per_batch=32, early_stopping_rounds=2
        ),
    )
    # Assert
    assert model.trained_rounds == model.best_round == 5
    assert all(b["global_wp"] > a["global_wp"] for a, b in zip(model.history, model.history[1:]))


def test_registry_rejects_artifact_type_mismatch(tmp_path):
    # Arrange
    from hft.models import GRUModel
    from hft.models.artifacts import read_registry, register_model

    model = GRUModel(hidden_size=2, num_layers=1)
    model.fitted = True
    model.save(tmp_path / "source")
    root = tmp_path / "registry"
    register_model(
        root,
        tmp_path / "source",
        instance_id="gru-test",
        model_ref="models/gru/v1",
        author="test",
        evaluation=dict(
            evaluation_id="local-001",
            source="local",
            score=0.1,
            protocol="fixture",
            dataset="fixture",
            environment="CPU",
        ),
    )
    path = root / "models/gru-test/metadata.yaml"
    metadata = OmegaConf.load(path)
    metadata.registry.artifact_type = "xgboost"
    OmegaConf.save(metadata, path)
    # Act / Assert
    with pytest.raises(ValueError, match="artifact type"):
        read_registry(root)


def test_generic_selection_keeps_batches_streaming():
    # Arrange
    import weakref

    from hft.models.boosting import _selected_source

    class Batch:
        def __init__(self, seq_ix):
            self.seq_ix = seq_ix

    class Source:
        def __init__(self):
            self.live = weakref.WeakSet()
            self.peak = 0

        def __iter__(self):
            for seq_ix in range(20):
                batch = Batch(seq_ix)
                self.live.add(batch)
                self.peak = max(self.peak, len(self.live))
                yield batch

    source = Source()
    # Act
    selected, ids = _selected_source(source, 12, 42)
    # Assert
    assert [b.seq_ix for b in selected] == ids
    assert [b.seq_ix for b in selected] == ids
    assert source.peak <= 2


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
@pytest.mark.parametrize("fault", ["reordered", "missing", "wrong"])
def test_native_feature_order_must_match_metadata(write_sequences, tmp_path, fault):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models import load_model
    from hft.models.boosting import BoostingTrainingConfig

    model = tiny_model()
    model.fit(
        SequenceDataset(write_sequences(ids=(11,), change=varying_columns)),
        training=BoostingTrainingConfig(device="cpu", rounds=2, rows_per_batch=32),
    )
    path = tmp_path / "artifact"
    model.save(path)
    weights = path / "weights.json"
    raw = json.loads(weights.read_text())
    names = raw["learner"]["feature_names"]
    if fault == "reordered":
        names[0], names[1] = names[1], names[0]
    elif fault == "missing":
        raw["learner"]["feature_names"] = []
    else:
        names[0] = "wrong"
    weights.write_text(json.dumps(raw))
    # Act / Assert
    with pytest.raises(ValueError, match="feature.*schema"):
        load_model(path)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Native XGBoost requires Python3.12")
@pytest.mark.parametrize("attribute", ["target_weights", "base_values", "nodes_values"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_registry_rejects_nonfinite_boosting_onnx(write_sequences, tmp_path, attribute, value):
    # Arrange
    import zipfile

    import onnx

    from hft.data import SequenceDataset
    from hft.models.artifacts import _registry_submission_info
    from hft.models.boosting import BoostingTrainingConfig
    from hft.submission.export import export_boosting
    from hft.utils import FEATURE_COLUMNS

    model = tiny_model()
    model.fit(
        SequenceDataset(write_sequences(ids=(11,), change=varying_columns)),
        training=BoostingTrainingConfig(device="cpu", rounds=2, rows_per_batch=128),
    )
    graph = onnx.load(export_boosting(model, tmp_path / "model.onnx"))
    found = next(a for a in graph.graph.node[0].attribute if a.name == attribute)
    found.floats[0] = value
    deployment = dict(
        format_version=5,
        kind="boosting",
        engine="xgboost_onnx",
        input_size=112,
        feature_columns=list(FEATURE_COLUMNS),
        feature_names=schema(),
        feature_schema_sha256=SCHEMA_HASH,
    )
    path = tmp_path / "corrupt.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("solution.py", "class PredictionModel:\n def predict(self, data): pass\n")
        archive.writestr("deployment.json", json.dumps(deployment))
        archive.writestr("model.onnx", graph.SerializeToString())
    # Act / Assert
    with pytest.raises(ValueError, match="finite"):
        _registry_submission_info(path)
