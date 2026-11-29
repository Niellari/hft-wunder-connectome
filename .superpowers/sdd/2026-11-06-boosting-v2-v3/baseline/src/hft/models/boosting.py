"""Causal tabular boosting; native estimators are imported only when needed."""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .base import BaseModel, BasePredictor, PredictionBatch


@dataclass(frozen=True)
class BoostingTrainingConfig:
    """Training settings independent of the recurrent PyTorch training loop."""

    rounds: int = 300
    learning_rate: float = 0.05099941750366501
    device: str = "cuda"
    seed: int = 42
    threads: int = 4
    max_train_batches: int | None = 512
    rows_per_batch: int | None = 1024
    early_stopping_rounds: int | None = None
    validation_sample_batches: int = 32
    validation_sample_seed: int = 42
    log_every_rounds: int = 10

    def __post_init__(self):
        for name in (
            "rounds",
            "threads",
            "validation_sample_batches",
            "seed",
            "validation_sample_seed",
            "log_every_rounds",
            "max_train_batches",
            "rows_per_batch",
            "early_stopping_rounds",
        ):
            value = getattr(self, name)
            if value is None and name in {
                "max_train_batches",
                "rows_per_batch",
                "early_stopping_rounds",
            }:
                continue
            minimum = 0 if name in {"seed", "validation_sample_seed", "log_every_rounds"} else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"invalid {name}")
        if self.rows_per_batch is not None and self.rows_per_batch > 19901:
            raise ValueError("rows_per_batch must not exceed 19901")
        if (
            type(self.learning_rate) not in (int, float)
            or not isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be finite and positive")
        if (
            not isinstance(self.device, str)
            or re.fullmatch(r"cpu|cuda(?::\d+)?", self.device) is None
        ):
            raise ValueError("device must be cpu, cuda or cuda:N")

    @classmethod
    def from_config(cls, config: Mapping):
        return cls(**dict(config))


class A192FeatureState:
    """Self-contained NumPy causal F2 subset, also bundled into solution.py."""

    @staticmethod
    def canonical_columns():
        return [
            f"i{i}_{g}{j}"
            for i in range(2)
            for g, n in (("p", 22), ("v", 22), ("dp", 4), ("dv", 4))
            for j in range(n)
        ] + [f"a{i}" for i in range(8)]

    def __init__(self, feature_names):
        columns = self.canonical_columns()
        if (
            isinstance(feature_names, (str, bytes))
            or not feature_names
            or any(not isinstance(name, str) for name in feature_names)
            or len(set(feature_names)) != len(feature_names)
        ):
            raise ValueError("feature_names must be a nonempty unique ordered schema")
        self.feature_names = tuple(feature_names)
        raw, ema, delta = [], [], []
        for position, name in enumerate(feature_names):
            if name in columns:
                raw.append((position, columns.index(name)))
                continue
            parts = name.split("_", 3)
            if len(parts) != 4 or parts[2] not in {"4", "16", "64"}:
                raise ValueError(f"invalid feature {name!r}")
            family, horizon, source = "_".join(parts[:2]), int(parts[2]), parts[3]
            if source not in columns:
                raise ValueError(f"unknown feature source {source!r}")
            price = source.startswith(("i0_p", "i1_p"))
            vt = source.startswith(("i0_v", "i1_v", "i0_dp", "i1_dp", "i0_dv", "i1_dv"))
            if family == "p_ema" and price:
                ema.append((position, columns.index(source), horizon))
            elif family == "vt_ema" and vt and horizon in (4, 16):
                ema.append((position, columns.index(source), horizon))
            elif family == "vt_delta" and vt and horizon in (4, 16):
                delta.append((position, columns.index(source), horizon))
            else:
                raise ValueError(f"invalid feature {name!r}")
        self.raw_positions = np.asarray([p for p, _ in raw], dtype=np.int64)
        self.raw_sources = np.asarray([s for _, s in raw], dtype=np.int64)
        self.ema_positions = np.asarray([p for p, _, _ in ema], dtype=np.int64)
        self.ema_sources = np.asarray([s for _, s, _ in ema], dtype=np.int64)
        self.alpha = np.asarray([2 / (h + 1) for _, _, h in ema], dtype=np.float32)
        self.delta_positions = np.asarray([p for p, _, _ in delta], dtype=np.int64)
        self.delta_sources = np.asarray([s for _, s, _ in delta], dtype=np.int64)
        self.delta_lags = np.asarray([h for _, _, h in delta], dtype=np.int64)
        self.reset()

    def reset(self):
        self.history = np.zeros((16, 112), dtype=np.float32)
        self.average = np.zeros(len(self.ema_sources), dtype=np.float32)
        self.count = self.position = 0

    def update(self, features):
        current = np.asarray(features, dtype=np.float32)
        if current.shape != (112,) or not np.isfinite(current).all():
            raise ValueError("expected 112 finite features")
        output = np.empty(len(self.feature_names), dtype=np.float32)
        output[self.raw_positions] = current[self.raw_sources]
        change = (
            current[self.ema_sources] - self.history[(self.position - 1) % 16, self.ema_sources]
            if self.count
            else np.zeros_like(self.average)
        )
        self.average = self.alpha * change + (np.float32(1) - self.alpha) * self.average
        output[self.ema_positions] = self.average
        difference = (
            current[self.delta_sources]
            - self.history[(self.position - self.delta_lags) % 16, self.delta_sources]
        )
        output[self.delta_positions] = np.where(self.count >= self.delta_lags, difference, 0)
        if not np.isfinite(output).all():
            raise ValueError("nonfinite generated features")
        self.history[self.position] = current
        self.position = (self.position + 1) % 16
        self.count += 1
        return output

    def transform(self, features):
        values = np.asarray(features, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 112 or not np.isfinite(values).all():
            raise ValueError("expected [N,112] finite features")
        output = np.empty((len(values), len(self.feature_names)), np.float32)
        for i, row in enumerate(values):
            output[i] = self.update(row)
        return output


def _schema_hash(names: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(list(names), separators=(",", ":")).encode()).hexdigest()


def _native_library():
    import sys

    if sys.version_info < (3, 12):
        raise RuntimeError("Native XGBoost requires the separate Python >=3.12 environment")
    try:
        import xgboost as xgb
    except ImportError as error:
        raise RuntimeError(
            "Install project dependencies in the Python >=3.12 boosting environment"
        ) from error
    return xgb


def _preflight_device(xgb, device):
    if device == "cpu":
        return
    import ctypes
    import os

    if not xgb.build_info().get("USE_CUDA"):
        raise ValueError("requested CUDA but this XGBoost build has no CUDA support")
    try:
        driver = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        count = ctypes.c_int()
        if driver.cuInit(0) != 0 or driver.cuDeviceGetCount(ctypes.byref(count)) != 0:
            raise ValueError("requested CUDA device is unavailable")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        available = count.value if visible is None else min(count.value, len(visible.split(",")))
        ordinal = int(device.split(":")[1]) if ":" in device else 0
        if visible in ("", "-1") or ordinal >= available:
            raise ValueError("requested CUDA device is unavailable")
    except OSError as error:
        raise ValueError("requested CUDA device is unavailable") from error


class _SelectedSource:
    """Re-iterable selected view; never retain the source's batch objects."""

    def __init__(self, data, ids):
        self.data = data
        self.sequence_ids = tuple(ids)
        self._chosen = frozenset(ids)

    def __iter__(self):
        for batch in self.data:
            if batch.seq_ix in self._chosen:
                yield batch
            del batch


def _selected_source(data, count, seed):
    from hft.data.datasets import SequenceDataset

    if iter(data) is data:
        raise ValueError("boosting data must be re-iterable")
    ids = list(data.sequence_ids) if isinstance(data, SequenceDataset) else [b.seq_ix for b in data]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("training requires nonempty data with unique sequence IDs")
    if count is not None and count < len(ids):
        positions = np.random.default_rng(seed).choice(len(ids), count, replace=False)
        chosen = {ids[int(i)] for i in positions}
        ids = [i for i in ids if i in chosen]
    if isinstance(data, SequenceDataset):
        return data.select(ids), ids
    return _SelectedSource(data, ids), ids


class XGBoostPredictor(BasePredictor):
    """Independent CPU snapshot with bounded causal feature history."""

    def __init__(self, model):
        if not model.fitted:
            raise ValueError("fit or load the model before prediction")
        self.booster = model.booster.copy()
        self.booster.set_param({"device": "cpu", "nthread": 1})
        self.best_round = model.best_round
        self.state = A192FeatureState(model.feature_names)

    def reset(self):
        self.state.reset()

    def predict_step(self, features):
        values = self.state.update(features)
        prediction = self.booster.inplace_predict(
            values[None], iteration_range=(0, self.best_round)
        )
        result = np.asarray(prediction[0], dtype=np.float32).copy()
        if result.shape != (2,) or not np.isfinite(result).all():
            raise ValueError("nonfinite or invalid model prediction")
        return result


class XGBoostModel(BaseModel):
    """Native two-target vector-leaf XGBoost with a causal F2 input subset."""

    model_kind = "boosting"
    engine = "xgboost"

    def __init__(
        self,
        feature_names,
        *,
        input_size=112,
        output_size=2,
        max_depth=5,
        min_child_weight=19.74076879748695,
        subsample=0.887847801371473,
        colsample_bytree=0.6003939968101376,
        reg_lambda=0.1755360591963206,
        reg_alpha=0.13997797105735274,
        gamma=2.728581516007416,
    ):
        from hft.utils import FEATURE_COLUMNS

        A192FeatureState(feature_names)
        if input_size != 112 or type(input_size) is not int or output_size != 2:
            raise ValueError("boosting requires canonical 112 inputs and two outputs")
        if (
            _schema_hash(feature_names)
            != "8b05e802a50e0db1148dddcd1e0d5d42a3e669250635278fcb301c87743d3d2c"
        ):
            raise ValueError("boosting v1 requires the frozen A-192 feature schema")
        if type(max_depth) is not int or not 1 <= max_depth <= 16:
            raise ValueError("max_depth must be in [1,16]")
        parameters = dict(
            max_depth=max_depth,
            min_child_weight=min_child_weight,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            reg_alpha=reg_alpha,
            gamma=gamma,
        )
        for name, value in parameters.items():
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"invalid tree parameter {name}")
            if name in {"subsample", "colsample_bytree"} and not 0 < value <= 1:
                raise ValueError(f"invalid tree parameter {name}")
        self.input_size = 112
        self.feature_names = tuple(feature_names)
        self.feature_columns = tuple(FEATURE_COLUMNS)
        self.architecture = dict(
            input_size=112, output_size=2, feature_names=list(feature_names), **parameters
        )
        self.tree_parameters = parameters
        self.resolved_config = {"model": self.architecture.copy()}
        self.booster = None
        self.fitted = self._loaded = False
        self.trained_rounds = self.best_round = 0
        self.history = []
        self.training_state = {}
        self.validation_report = None

    def validate_batch(self, batch):
        batch.validate()
        if batch.features.shape[1] != 112 or (
            batch.feature_columns is not None
            and tuple(batch.feature_columns) != self.feature_columns
        ):
            raise ValueError("boosting requires canonical feature column order and width")

    def _matrix(self, source, count, *, scored=False):
        from hft.utils import SEQUENCE_LENGTH

        size = len(source.sequence_ids) if hasattr(source, "sequence_ids") else len(source)
        steps = (
            np.arange(99, SEQUENCE_LENGTH, dtype=np.int64)
            if count is None
            else np.linspace(99, SEQUENCE_LENGTH - 1, count, dtype=np.int64)
        )
        x = np.empty((size * len(steps), 192), np.float32)
        y = np.empty((len(x), 2), np.float32)
        offset = 0
        for batch in source:
            self.validate_batch(batch)
            if batch.targets is None:
                raise ValueError("training requires finite targets")
            values = A192FeatureState(self.feature_names).transform(batch.features)
            selected = steps
            if scored:
                if batch.is_scored is None:
                    raise ValueError("early stopping requires official scored validation")
                selected = steps[batch.is_scored[steps] & batch.need_prediction[steps]]
            stop = offset + len(selected)
            x[offset:stop], y[offset:stop] = values[selected], batch.targets[selected]
            offset = stop
        if offset == 0:
            raise ValueError("validation has no scored rows")
        return x[:offset], y[:offset], steps

    def fit(self, train_data, *, val_data=None, training, checkpoint_dir=None):
        import time
        from dataclasses import asdict

        from loguru import logger

        from hft.data.datasets import SequenceDataset
        from hft.evaluation.evaluator import evaluate
        from hft.models.training import describe_source
        from hft.utils import weighted_pearson

        if self._loaded:
            raise ValueError(
                "fit on a loaded boosting artifact is not supported; create a fresh model"
            )
        if not isinstance(training, BoostingTrainingConfig):
            raise ValueError("XGBoost requires BoostingTrainingConfig")
        if val_data is not None and iter(val_data) is val_data:
            raise ValueError("validation data must be re-iterable")
        source, ids = _selected_source(train_data, training.max_train_batches, training.seed)
        val_ids = (
            []
            if val_data is None
            else list(val_data.sequence_ids)
            if isinstance(val_data, SequenceDataset)
            else [b.seq_ix for b in val_data]
        )
        if set(ids).intersection(val_ids):
            raise ValueError("train/validation sequence IDs overlap")
        if training.early_stopping_rounds and val_data is None:
            raise ValueError("early stopping requires scored validation")
        xgb = _native_library()
        _preflight_device(xgb, training.device)
        self.fitted = False
        self.history = []
        self.validation_report = None
        start = time.perf_counter()
        x, y, steps = self._matrix(source, training.rows_per_batch)
        train = xgb.QuantileDMatrix(
            x,
            label=y,
            feature_names=list(self.feature_names),
            max_bin=256,
            nthread=training.threads,
        )
        evaluations = [(train, "train")]
        monitor_ids = []
        monitor_targets = None
        if training.early_stopping_rounds:
            monitor, monitor_ids = _selected_source(
                val_data, training.validation_sample_batches, training.validation_sample_seed
            )
            vx, monitor_targets, _ = self._matrix(monitor, None, scored=True)
            valid = xgb.QuantileDMatrix(
                vx,
                label=monitor_targets,
                ref=train,
                max_bin=256,
                feature_names=list(self.feature_names),
                nthread=training.threads,
            )
            evaluations.append((valid, "monitor"))
        model = self
        monitor_score = {}

        class Progress(xgb.callback.TrainingCallback):
            def __init__(self):
                self.best_score = float("-inf")
                self.best_iteration = 0

            def after_iteration(self, estimator, epoch, evals_log):
                row = {
                    "round": epoch + 1,
                    "rmse": float(evals_log["train"]["rmse"][-1]),
                    "elapsed_seconds": time.perf_counter() - start,
                }
                if "monitor" in evals_log:
                    # XGBoost's eval log rounds custom metrics to six decimals.
                    # Keep original precision for history and stopping decisions.
                    row["global_wp"] = monitor_score["value"]
                    if row["global_wp"] > self.best_score:
                        self.best_score = row["global_wp"]
                        self.best_iteration = epoch
                        estimator.set_attr(
                            best_iteration=str(epoch), best_score=str(self.best_score)
                        )
                model.history.append(row)
                if training.log_every_rounds and (epoch + 1) % training.log_every_rounds == 0:
                    logger.info(
                        "Boosting round={}/{} rmse={:.6g} monitor_wp={} elapsed={:.2f}s",
                        epoch + 1,
                        training.rounds,
                        row["rmse"],
                        row.get("global_wp"),
                        row["elapsed_seconds"],
                    )
                return bool(
                    training.early_stopping_rounds
                    and epoch - self.best_iteration >= training.early_stopping_rounds
                )

        train_identity = id(train)

        def metric(predictions, matrix):
            if id(matrix) == train_identity:
                return "global_wp", 0.0
            p = np.asarray(predictions).reshape(-1, 2)
            value = np.mean([weighted_pearson(monitor_targets[:, i], p[:, i]) for i in range(2)])
            monitor_score["value"] = float(value)
            return "global_wp", float(value)

        parameters = dict(
            self.tree_parameters,
            booster="gbtree",
            tree_method="hist",
            multi_strategy="multi_output_tree",
            objective="reg:squarederror",
            max_bin=256,
            learning_rate=training.learning_rate,
            device=training.device,
            seed=training.seed,
            nthread=training.threads,
        )
        self.booster = xgb.train(
            parameters,
            train,
            num_boost_round=training.rounds,
            evals=evaluations,
            verbose_eval=False,
            callbacks=[Progress()],
            custom_metric=metric if training.early_stopping_rounds else None,
            early_stopping_rounds=None,
        )
        actual_device = json.loads(self.booster.save_config())["learner"]["generic_param"]["device"]
        if training.device.startswith("cuda") and not actual_device.startswith("cuda"):
            raise ValueError("XGBoost did not use the requested CUDA device")
        self.trained_rounds = self.booster.num_boosted_rounds()
        self.best_round = (
            self.booster.best_iteration + 1
            if training.early_stopping_rounds
            else self.trained_rounds
        )
        self.training_state = dict(
            train_seq_ids=ids,
            train_batches=len(ids),
            train_rows=len(x),
            train_steps=steps.tolist(),
            monitor_seq_ids=monitor_ids,
            training=asdict(training),
            actual_device=actual_device,
            xgboost_version=xgb.__version__,
            source=describe_source(source),
            fit_seconds=time.perf_counter() - start,
        )
        self.fitted = True
        evaluations.clear()
        del train, x, y
        if val_data is not None:
            self.validation_report = evaluate(
                self, val_data, split="valid", scoring_policy="official"
            )
            self.validation_report.update(
                scope="limited" if getattr(val_data, "max_sequences", None) else "full",
                validation_seq_ids=val_ids,
            )
        if checkpoint_dir is not None:
            from pathlib import Path

            self.save(Path(checkpoint_dir) / f"round-{self.trained_rounds:06d}")
        return self

    def create_predictor(self):
        return XGBoostPredictor(self)

    def predict(self, data):
        runtime = self.create_predictor()
        seen = set()
        for batch in data:
            self.validate_batch(batch)
            if batch.seq_ix in seen:
                raise ValueError("duplicate prediction sequence ID")
            seen.add(batch.seq_ix)
            runtime.reset()
            features = runtime.state.transform(batch.features)
            values = runtime.booster.inplace_predict(features, iteration_range=(0, self.best_round))
            predictions = np.asarray(values, dtype=np.float32).copy()
            if predictions.shape != (len(batch.steps), 2) or not np.isfinite(predictions).all():
                raise ValueError("nonfinite model output")
            yield PredictionBatch(batch, predictions)

    def save(self, path):
        from .artifacts import save_model

        save_model(self, path)

    @classmethod
    def load(cls, path):
        from .artifacts import load_model

        model = load_model(path)
        if not isinstance(model, cls):
            raise ValueError("artifact does not contain XGBoost")
        return model
