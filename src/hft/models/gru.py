"""Trainable causal GRU and frozen pretrained ONNX baseline."""

from collections.abc import Iterable, Iterator
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from hft.data.datasets import SequenceBatch
from hft.utils import FEATURE_COLUMNS

from .base import BaseModel, BasePredictor, PredictionBatch, PyTorchModel
from .training import _clip_grad_norm_float64_ as _clip_grad_norm_float64_
from .training import fit_recurrent_batch


class GRUNetwork(nn.Module):
    def __init__(self, hidden_size=128, num_layers=2, dropout=0.0, input_size=None):
        super().__init__()
        input_size = len(FEATURE_COLUMNS) if input_size is None else input_size
        for name, value in (
            ("hidden_size", hidden_size),
            ("num_layers", num_layers),
            ("input_size", input_size),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            not isinstance(dropout, (float, int))
            or isinstance(dropout, bool)
            or not 0 <= dropout < 1
        ):
            raise ValueError("dropout must be in [0, 1)")
        if num_layers == 1 and dropout:
            raise ValueError("GRU dropout requires at least two layers")
        self.hidden_size, self.num_layers = hidden_size, num_layers
        self.input_size = input_size
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden_size, 2)

    def initial_state(self, batch_size: int) -> torch.Tensor:
        """Creates independent states for the batched recurrent streams."""
        return next(self.parameters()).new_zeros(self.num_layers, batch_size, self.hidden_size)

    def detach_state(self, state: torch.Tensor) -> torch.Tensor:
        """Keeps context values while truncating the backward graph."""
        return state.detach()

    def clone_state(self, state: torch.Tensor) -> torch.Tensor:
        """Copies a detached recurrent state for a transactional retry."""
        return state.detach().clone()

    def state_isfinite(self, state: torch.Tensor) -> torch.Tensor:
        """Checks all recurrent state values on their current device."""
        return torch.isfinite(state).all()

    def forward(self, features, hidden):
        output, next_hidden = self.gru(features, hidden)
        return self.head(output), next_hidden


class GRUPredictor(BasePredictor):
    def __init__(self, network: GRUNetwork):
        self.network = deepcopy(network).cpu().eval()
        self.reset()

    def reset(self):
        self.hidden = self.network.initial_state(1)

    def predict_step(self, features):
        features = np.asarray(features, dtype=np.float32)
        if features.shape != (self.network.input_size,) or not np.isfinite(features).all():
            raise ValueError(f"expected {self.network.input_size} finite features")
        with torch.inference_mode():
            output, hidden = self.network(
                torch.from_numpy(features.copy()).reshape(1, 1, self.network.input_size),
                self.hidden,
            )
        value = output[0, 0].numpy().copy()
        if not np.isfinite(value).all() or not torch.isfinite(hidden).all():
            raise ValueError("nonfinite model output or hidden state")
        self.hidden = hidden
        return value


class GRUModel(PyTorchModel):
    model_kind = "gru"

    def __init__(self, hidden_size=128, num_layers=2, dropout=0.0, input_size=None, output_size=2):
        input_size = len(FEATURE_COLUMNS) if input_size is None else input_size
        if output_size != 2:
            raise ValueError("Connectome requires two outputs")
        architecture = dict(
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            input_size=input_size,
            output_size=output_size,
        )
        super().__init__(GRUNetwork(hidden_size, num_layers, dropout, input_size), architecture)

    def create_predictor(self):
        if not self.fitted:
            raise ValueError("fit or load the model before prediction")
        return GRUPredictor(self.network)

    def predict(self, data: Iterable[SequenceBatch]) -> Iterator[PredictionBatch]:
        return self._predict_recurrent(data)

    def fit_batch(self, batches, *, optimizer, training, collect_predictions=True, epoch=0):
        return fit_recurrent_batch(
            getattr(self, "_execution_network", self.network),
            batches,
            optimizer=optimizer,
            training=training,
            collect_predictions=collect_predictions,
            epoch=epoch,
        )


def validate_affine_calibration(value):
    """Validate and normalize the two stored float32 operations."""
    if not isinstance(value, dict) or set(value) != {"a", "b"}:
        raise ValueError("invalid calibration: expected a and b")
    result = {}
    for key in ("a", "b"):
        values = value[key]
        if (
            not isinstance(values, list)
            or len(values) != 2
            or any(type(v) not in (int, float) for v in values)
        ):
            raise ValueError("invalid calibration coefficients")
        with np.errstate(over="ignore"):
            array = np.asarray(values, np.float32)
        if not np.isfinite(array).all():
            raise ValueError("nonfinite calibration coefficients")
        result[key] = array.tolist()
    return result


def pretrained_gru_states():
    return [
        dict(input=f"hidden_{i}", output=f"next_hidden_{i}", shape=[1, 1, 128], dtype="float32")
        for i in range(2)
    ]


class PretrainedGRUPredictor(BasePredictor):
    """CPU ONNX streaming with disjoint input/output state banks."""

    def __init__(self, model, *, raw=False):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            model.onnx_bytes, sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = {n.name: n for n in self.session.get_inputs()}
        outputs = {n.name: n for n in self.session.get_outputs()}
        expected_inputs = {
            "features": [1, 1, 112],
            "hidden_0": [1, 1, 128],
            "hidden_1": [1, 1, 128],
        }
        expected_outputs = {
            "prediction": [1, 1, 2],
            "next_hidden_0": [1, 1, 128],
            "next_hidden_1": [1, 1, 128],
        }
        for actual, expected in ((inputs, expected_inputs), (outputs, expected_outputs)):
            if set(actual) != set(expected) or any(
                actual[k].shape != shape or actual[k].type != "tensor(float)"
                for k, shape in expected.items()
            ):
                raise ValueError("invalid pretrained GRU ONNX interface")
        calibration = validate_affine_calibration(model.calibration)
        self.a, self.b = (np.asarray(calibration[k], np.float32) for k in ("a", "b"))
        self.raw = raw
        self.features = np.empty((1, 1, 112), np.float32)
        self.prediction = np.empty((1, 1, 2), np.float32)
        self._banks = [np.zeros((2, 1, 1, 128), np.float32) for _ in range(2)]
        self._bindings, self._references = [], []
        for source in range(2):
            binding, refs = self.session.io_binding(), []
            for name, array in [
                ("features", self.features),
                *[(f"hidden_{i}", self._banks[source][i]) for i in range(2)],
            ]:
                ref = ort.OrtValue.ortvalue_from_numpy(array)
                binding.bind_ortvalue_input(name, ref)
                refs.append(ref)
            for name, array in [
                ("prediction", self.prediction),
                *[(f"next_hidden_{i}", self._banks[1 - source][i]) for i in range(2)],
            ]:
                ref = ort.OrtValue.ortvalue_from_numpy(array)
                binding.bind_ortvalue_output(name, ref)
                refs.append(ref)
            self._bindings.append(binding)
            self._references.append(refs)
        self.reset()

    @property
    def states(self):
        return self._banks[self._source]

    def reset(self):
        self._source = 0
        self._banks[0].fill(0)

    def predict_step(self, features):
        features = np.asarray(features, np.float32)
        if features.shape != (112,) or not np.isfinite(features).all():
            raise ValueError("expected 112 finite features")
        self.features[0, 0] = features
        self.session.run_with_iobinding(self._bindings[self._source])
        target = 1 - self._source
        if not np.isfinite(self.prediction).all() or not np.isfinite(self._banks[target]).all():
            raise ValueError("nonfinite GRU prediction or state")
        value = self.prediction[0, 0].copy()
        if not self.raw:
            value = value * self.a
            value = value + self.b
            if not np.isfinite(value).all():
                raise ValueError("nonfinite calibrated prediction")
        self._source = target
        return value


class PretrainedGRUModel(BaseModel):
    """Original baseline weights, frozen network and separate affine calibration."""

    model_kind = "gru"
    engine = "onnxruntime"
    model_ref = "models/gru/v3"

    def __init__(self, source, input_size=112, output_size=2, calibration=None):
        import hashlib
        from pathlib import Path

        import onnx
        from onnx import numpy_helper

        if type(input_size) is not int or input_size != 112 or output_size != 2:
            raise ValueError("pretrained baseline requires 112 inputs and two outputs")
        self.onnx_bytes = Path(source).read_bytes()
        self.source_sha256 = hashlib.sha256(self.onnx_bytes).hexdigest()
        graph = onnx.load_model_from_string(self.onnx_bytes)
        onnx.checker.check_model(graph)
        if any(not np.isfinite(numpy_helper.to_array(t)).all() for t in graph.graph.initializer):
            raise ValueError("nonfinite ONNX weights")
        self.input_size = 112
        self.feature_columns = tuple(FEATURE_COLUMNS)
        self.calibration = validate_affine_calibration(
            calibration if calibration is not None else dict(a=[1.0, 1.0], b=[0.0, 0.0])
        )
        self.provenance = dict(source_sha256=self.source_sha256)
        self.resolved_config = {}
        self.history = []
        self.fitted = True
        self.create_predictor()  # Validate the external interface before accepting the source.

    def fit(self, train_data, *, val_data=None, training=None, checkpoint_dir=None):
        raise ValueError("pretrained GRU is frozen; use the calibrate workflow")

    def validate_batch(self, batch):
        batch.validate()
        if batch.features.shape[1] != 112 or (
            batch.feature_columns is not None
            and tuple(batch.feature_columns) != self.feature_columns
        ):
            raise ValueError("pretrained GRU requires the canonical feature schema")

    def create_predictor(self, *, raw=False):
        return PretrainedGRUPredictor(self, raw=raw)

    def save(self, path):
        from .artifacts import save_model

        save_model(self, path)

    @classmethod
    def load(cls, path):
        from .artifacts import load_model

        model = load_model(path)
        if not isinstance(model, cls):
            raise ValueError("artifact is not a pretrained GRU")
        return model
