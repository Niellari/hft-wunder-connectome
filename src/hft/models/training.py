from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 1
    chunk_length: int = 512
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    gradient_clip: float = 1.0
    device: str = "cpu"
    seed: int = 42
    log_every_sequences: int = 5

    def __post_init__(self):
        for name in ("epochs", "chunk_length", "seed", "log_every_sequences"):
            value = getattr(self, name)
            if type(value) is not int or value < (
                0 if name in {"seed", "log_every_sequences"} else 1
            ):
                raise ValueError(f"{name} must be an integer in the allowed range")
        for name in ("learning_rate", "weight_decay", "gradient_clip"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not isfinite(value)
                or value < 0
                or (name != "weight_decay" and value == 0)
            ):
                raise ValueError(f"invalid {name}")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("device must be a nonempty string")

    @classmethod
    def from_config(cls, config: Mapping) -> "TrainingConfig":
        return cls(**dict(config))


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    training_mse: float
    validation: dict | None = None
