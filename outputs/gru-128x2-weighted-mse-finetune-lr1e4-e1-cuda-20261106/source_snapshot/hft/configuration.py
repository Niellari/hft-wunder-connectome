from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig


def resolve_path(project_root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def compose_notebook_config(
    config_dir: Path, config_name: str, *, project_root: Path, overrides: list[str] | None = None
) -> DictConfig:
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir.resolve())):
        cfg = compose(config_name=config_name, overrides=overrides or [])
    cfg.project_root = str(project_root.resolve())
    return cfg
