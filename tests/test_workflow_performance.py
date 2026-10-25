import json
import subprocess
from pathlib import Path

from omegaconf import OmegaConf

from hft.configuration import compose_notebook_config
from hft.models.gru import GRUModel
from hft.scripts import workflows
from hft.scripts.workflows import evaluate_from_config
from hft.utils import FEATURE_COLUMNS


def test_workflow_compares_explicit_checkpoints_on_one_validation_scope(write_sequences, tmp_path):
    # Arrange
    valid = write_sequences(ids=(11,))
    for name in ("first", "second"):
        model = GRUModel(input_size=2, hidden_size=1, num_layers=1)
        model.fitted = True
        model.save(tmp_path / name)
    root = Path(__file__).resolve().parents[1]
    cfg = compose_notebook_config(root / "src/hft/configs", "workflow", project_root=tmp_path)
    cfg.data.valid, cfg.data.split = valid.name, "valid"
    cfg.data.feature_columns = FEATURE_COLUMNS[:2]
    cfg.data.max_sequences = 1
    cfg.outputs.report = "comparison.json"
    OmegaConf.set_struct(cfg, False)
    cfg = OmegaConf.merge(
        cfg,
        {
            "evaluation": {
                "checkpoints": ["first", "second"],
                "device": "cpu",
                "batch_size": 2,
                "chunk_length": 1000,
            }
        },
    )

    # Act
    report = evaluate_from_config(cfg, validation_only=True)

    # Assert
    assert report["scope"] == "limited"
    assert report["validation_seq_ids"] == [11]
    assert len(report["reports"]) == 2
    assert (tmp_path / "comparison.json").exists()


def test_distributed_tuning_isolates_candidate_processes(tmp_path, monkeypatch):
    # Arrange
    from dataclasses import asdict

    from hft.models import TrainingConfig

    config = OmegaConf.create(
        {
            "project_root": str(tmp_path),
            "training": asdict(
                TrainingConfig(
                    strategy="ddp",
                    chunk_length=20000,
                    tuning={"enabled": True, "batch_sizes": [1, 2], "chunk_lengths": []},
                )
            ),
        }
    )
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "test-isolated-probes")
    launched = []

    def launch(command, **kwargs):
        path = Path(command[command.index("--config-path") + 1])
        name = command[command.index("--config-name") + 1]
        candidate = OmegaConf.load(path / f"{name}.yaml")
        launched.append((candidate, kwargs["env"]))
        size = candidate.training.batch_size
        Path(candidate._training_probe.report).write_text(
            json.dumps(
                {
                    "status": "ok",
                    "batch_size": size,
                    "chunk_length": 20000,
                    "rows_per_second": 100 * size,
                    "memory_headroom_fraction": 0.5,
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(workflows.subprocess, "run", launch)

    # Act
    result = workflows._isolated_distributed_settings(config)

    # Assert
    assert result.training.batch_size == 2
    assert config.training.batch_size == 1
    assert not result.training.tuning.enabled
    assert len(launched) == 2
    assert all("RANK" not in environment for _, environment in launched)
    assert launched[0][0]._training_probe.report != launched[1][0]._training_probe.report
