"""Copied as solution.py; imports only deployment dependencies."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


class PredictionModel:
    def __init__(self):
        root = Path(__file__).resolve().parent
        metadata = json.loads((root / "deployment.json").read_text(encoding="utf-8"))
        version = metadata.get("format_version")
        if type(version) is not int or version not in (2, 3):
            raise ValueError("unsupported deployment format")
        self.input_size = metadata.get("input_size")
        if type(self.input_size) is not int or self.input_size <= 0:
            raise ValueError("invalid deployment input size")
        if version == 2:
            if any(
                type(metadata.get(key)) is not int or metadata[key] <= 0
                for key in ("num_layers", "hidden_size")
            ):
                raise ValueError("invalid deployment hidden shape")
            self.hidden_shape = (metadata["num_layers"], 1, metadata["hidden_size"])
            self.state_specs = [
                dict(
                    input="hidden",
                    output="next_hidden",
                    shape=list(self.hidden_shape),
                    dtype="float32",
                )
            ]
        else:
            canonical = [
                f"i{i}_{group}{j}"
                for i in range(2)
                for group, count in (("p", 22), ("v", 22), ("dp", 4), ("dv", 4))
                for j in range(count)
            ] + [f"a{i}" for i in range(8)]
            if (
                metadata.get("kind") != "deeplob"
                or self.input_size != 112
                or metadata.get("feature_columns") != canonical
            ):
                raise ValueError("invalid DeepLOB feature schema")
            self.state_specs = metadata.get("states")
            if not isinstance(self.state_specs, list) or len(self.state_specs) != 23:
                raise ValueError("expected 23 state descriptions")
            for i, spec in enumerate(self.state_specs):
                if (
                    not isinstance(spec, dict)
                    or set(spec) != {"input", "output", "shape", "dtype"}
                    or spec["input"] != f"state_{i}"
                    or spec["output"] != f"next_state_{i}"
                    or spec["dtype"] != "float32"
                    or not isinstance(spec["shape"], list)
                    or len(spec["shape"]) != (4 if i < 21 else 3)
                    or any(type(d) is not int or d <= 0 for d in spec["shape"])
                ):
                    raise ValueError("invalid state description")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(root / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = {node.name: node for node in self.session.get_inputs()}
        outputs = {node.name: node for node in self.session.get_outputs()}
        if (
            set(inputs) != {"features", *[s["input"] for s in self.state_specs]}
            or set(outputs) != {"prediction", *[s["output"] for s in self.state_specs]}
            or inputs["features"].shape != [1, 1, self.input_size]
            or inputs["features"].type != "tensor(float)"
        ):
            raise ValueError("deployment does not match ONNX interface")
        for spec in self.state_specs:
            for nodes, key in ((inputs, "input"), (outputs, "output")):
                node = nodes[spec[key]]
                if node.shape != spec["shape"] or node.type != "tensor(float)":
                    raise ValueError("state description does not match ONNX")
        self.states = [np.zeros(s["shape"], np.float32) for s in self.state_specs]
        if version == 2:
            self.hidden = self.states[0]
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
        states = (
            [np.zeros(s["shape"], np.float32) for s in self.state_specs]
            if new_sequence
            else self.states
        )
        prediction, *next_states = self.session.run(
            ["prediction", *[s["output"] for s in self.state_specs]],
            {
                "features": state.reshape(1, 1, self.input_size),
                **{s["input"]: v for s, v in zip(self.state_specs, states, strict=True)},
            },
        )
        if prediction.shape != (1, 1, 2):
            raise ValueError("invalid model prediction shape")
        value = np.asarray(prediction[0, 0], np.float32)
        if (
            value.shape != (2,)
            or not np.isfinite(value).all()
            or any(
                v.shape != tuple(s["shape"]) or v.dtype != np.float32 or not np.isfinite(v).all()
                for s, v in zip(self.state_specs, next_states, strict=True)
            )
        ):
            raise ValueError("invalid model prediction or state")
        self.current_seq_ix, self.previous_step, self.states = seq, step, next_states
        if hasattr(self, "hidden_shape"):
            self.hidden = self.states[0]
        return value.copy() if data_point.need_prediction else None
