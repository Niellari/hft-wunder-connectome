from pathlib import Path

import onnx
import torch

from hft.models.deeplob import DeepLOBModel
from hft.models.gru import GRUModel


class _FlatDeepLOB(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, features, *state):
        prediction, next_state = self.network(features, state)
        return (prediction, *next_state)


def export_deeplob(model: DeepLOBModel, output: Path) -> Path:
    """Exports one streaming step with every configured state as an ONNX tensor."""
    runtime = model.create_predictor()
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"ONNX output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        _FlatDeepLOB(runtime.network).eval(),
        (torch.zeros(1, 1, model.input_size), *runtime.state),
        str(output),
        input_names=["features", *[f"state_{i}" for i in range(len(runtime.state))]],
        output_names=["prediction", *[f"next_state_{i}" for i in range(len(runtime.state))]],
        opset_version=17,
        dynamo=False,
        external_data=False,
    )
    onnx.checker.check_model(onnx.load(output))
    return output


def export_gru(model: GRUModel, output: Path) -> Path:
    runtime = model.create_predictor()
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"ONNX output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Explicit legacy exporter supports ONNX GRU with state inputs. Fixed batch/step is intentional.
    torch.onnx.export(
        runtime.network,
        (torch.zeros(1, 1, model.input_size), runtime.hidden),
        str(output),
        input_names=["features", "hidden"],
        output_names=["prediction", "next_hidden"],
        opset_version=17,
        dynamo=False,
        external_data=False,
    )
    onnx.checker.check_model(onnx.load(output))
    return output
