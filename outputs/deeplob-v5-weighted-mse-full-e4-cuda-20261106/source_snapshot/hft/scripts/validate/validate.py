import json

import hydra
from omegaconf import DictConfig

from hft.scripts.workflows import evaluate_from_config


@hydra.main(version_base="1.3", config_path="../../configs", config_name="workflow")
def main(cfg: DictConfig):
    print(json.dumps(evaluate_from_config(cfg, validation_only=True)))


if __name__ == "__main__":
    main()
