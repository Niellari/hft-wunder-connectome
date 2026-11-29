"""Choose the fixed-mini winner and publish portable inference weights."""

import json
import sys
from pathlib import Path

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out / "source_snapshot"))
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from hft.models import load_model  # noqa: E402

launch = OmegaConf.load(out / "launch-config.yaml")
previous_selection = Path(launch.project_root) / launch.previous_selection
# Include the previous mini-validation winner as a protected candidate.
candidates = [json.loads(previous_selection.read_text())["selected"]]
for path in sorted((out / "checkpoints").glob("*/metadata.yaml")):
    metadata = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    value = metadata.get("validation")
    if value and value.get("scope") == "mini":
        candidates.append(
            dict(
                artifact=str(path.parent),
                mini_wp=value["weighted_pearson"],
                train_batches=value["train_batches_seen"],
            )
        )
best = max(candidates, key=lambda item: item["mini_wp"])
(out / "best-mini-candidate.json").write_text(
    json.dumps(
        dict(
            candidates=candidates,
            selected=best,
            selection="maximum fixed-mini50 WP before viewing full candidate scores",
        ),
        indent=2,
    )
)
model = load_model(Path(best["artifact"]))
model.resolved_config["experiment_selection"] = best
model.save(out / "best-mini-artifact")
restored = load_model(out / "best-mini-artifact")
assert all(
    torch.equal(value, restored.network.state_dict()[key])
    for key, value in model.network.state_dict().items()
)
print(json.dumps(best), flush=True)
