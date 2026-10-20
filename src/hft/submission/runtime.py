"""Copied as solution.py; imports only deployment dependencies."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


class PredictionModel:
    def __init__(self):
        root = Path(__file__).resolve().parent
        metadata = json.loads((root / "deployment.json").read_text(encoding="utf-8"))
        if metadata.get("format_version") != 2:
            raise ValueError("unsupported deployment format")
        self.input_size = metadata.get("input_size")
        if type(self.input_size) is not int or self.input_size <= 0:
            raise ValueError("invalid deployment input size")
        self.hidden_shape = (metadata["num_layers"], 1, metadata["hidden_size"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(root / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.hidden = np.zeros(self.hidden_shape, np.float32)
        self.current_seq_ix = None
        self.previous_step = None

    def predict(self, data_point):
        seq, step = int(data_point.seq_ix), int(data_point.step_in_seq)
        new_sequence = seq != self.current_seq_ix
        if new_sequence and step != 0:
            raise ValueError("a new sequence must start at step zero")
        if not new_sequence and step != self.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")
        if not 0 <= step < 20_000 or bool(data_point.need_prediction) != (step >= 99):
            raise ValueError("invalid step or warm-up flag")
        state = np.asarray(data_point.state, np.float32)
        if state.shape != (self.input_size,) or not np.isfinite(state).all():
            raise ValueError(f"expected {self.input_size} finite features")
        hidden = np.zeros(self.hidden_shape, np.float32) if new_sequence else self.hidden
        prediction, next_hidden = self.session.run(
            ["prediction", "next_hidden"],
            {"features": state.reshape(1, 1, self.input_size), "hidden": hidden},
        )
        value = np.asarray(prediction[0, 0], np.float32)
        if (
            value.shape != (2,)
            or not np.isfinite(value).all()
            or next_hidden.shape != self.hidden_shape
            or not np.isfinite(next_hidden).all()
        ):
            raise ValueError("invalid model prediction or state")
        self.current_seq_ix, self.previous_step, self.hidden = seq, step, next_hidden
        return value.copy() if data_point.need_prediction else None
