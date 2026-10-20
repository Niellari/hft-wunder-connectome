from pathlib import Path

import onnx
import torch

from hft.models.gru import GRUModel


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
