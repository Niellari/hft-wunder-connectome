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


def export_boosting(model, output: Path) -> Path:
    """Export numerical two-target vector-leaf trees without a converter dependency."""
    import json
    import math

    from onnx import TensorProto, helper

    from hft.models.boosting import XGBoostModel

    if not isinstance(model, XGBoostModel) or not model.fitted or model.booster is None:
        raise ValueError("fit or load XGBoost before export")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"ONNX output already exists: {output}")
    raw = json.loads(model.booster.save_raw(raw_format="json"))["learner"]
    booster = raw["gradient_booster"]
    if booster["name"] != "gbtree" or raw["objective"]["name"] != "reg:squarederror":
        raise ValueError("only numerical squared-error gbtree export is supported")
    forest = booster["model"]
    if not 1 <= model.best_round <= model.trained_rounds:
        raise ValueError("invalid boosting inference prefix")
    base = [float(x) for x in json.loads(raw["learner_model_param"]["base_score"])]
    if len(base) != 2 or not all(math.isfinite(x) for x in base):
        raise ValueError("invalid vector intercept")
    keys = [
        "nodes_treeids",
        "nodes_nodeids",
        "nodes_featureids",
        "nodes_values",
        "nodes_modes",
        "nodes_truenodeids",
        "nodes_falsenodeids",
        "nodes_missing_value_tracks_true",
        "target_treeids",
        "target_nodeids",
        "target_ids",
        "target_weights",
    ]
    attrs = {name: [] for name in keys}
    stop = int(forest["iteration_indptr"][model.best_round])
    for tree_id, tree in enumerate(forest["trees"][:stop]):
        count = int(tree["tree_param"]["num_nodes"])
        if (
            int(tree["tree_param"]["size_leaf_vector"]) != 2
            or any(tree["split_type"])
            or len(tree["base_weights"]) != count * 2
        ):
            raise ValueError("unsupported vector-leaf tree layout")
        for node in range(count):
            left, right = tree["left_children"][node], tree["right_children"][node]
            leaf = left == -1
            # Vector-leaf JSON reuses right_children on leaves for a leaf index.
            if not leaf and not (0 <= left < count and 0 <= right < count):
                raise ValueError("invalid tree child index")
            feature = int(tree["split_indices"][node])
            threshold = 0.0 if leaf else float(tree["split_conditions"][node])
            if not 0 <= feature < len(model.feature_names) or not math.isfinite(threshold):
                raise ValueError("invalid tree split")
            for name, value in dict(
                nodes_treeids=tree_id,
                nodes_nodeids=node,
                nodes_featureids=feature,
                nodes_values=threshold,
                nodes_modes="LEAF" if leaf else "BRANCH_LT",
                nodes_truenodeids=0 if leaf else left,
                nodes_falsenodeids=0 if leaf else right,
                nodes_missing_value_tracks_true=int(tree["default_left"][node]),
            ).items():
                attrs[name].append(value)
            if leaf:
                for target in range(2):
                    weight = float(tree["base_weights"][node * 2 + target])
                    if not math.isfinite(weight):
                        raise ValueError("nonfinite leaf weight")
                    attrs["target_treeids"].append(tree_id)
                    attrs["target_nodeids"].append(node)
                    attrs["target_ids"].append(target)
                    attrs["target_weights"].append(weight)
    node = helper.make_node(
        "TreeEnsembleRegressor",
        ["features"],
        ["prediction"],
        domain="ai.onnx.ml",
        n_targets=2,
        base_values=base,
        aggregate_function="SUM",
        post_transform="NONE",
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "XGBoost",
        [
            helper.make_tensor_value_info(
                "features", TensorProto.FLOAT, ["N", len(model.feature_names)]
            )
        ],
        [helper.make_tensor_value_info("prediction", TensorProto.FLOAT, ["N", 2])],
    )
    graph_model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", 3)],
        ir_version=9,
    )
    onnx.checker.check_model(graph_model)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(graph_model, output)
    return output


def export_pretrained_gru(model, output: Path) -> Path:
    """Copy the validated original graph without changing its arithmetic."""
    from hft.models.gru import PretrainedGRUModel

    if not isinstance(model, PretrainedGRUModel):
        raise ValueError("expected frozen pretrained GRU")
    model.create_predictor()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(model.onnx_bytes)
    return output
