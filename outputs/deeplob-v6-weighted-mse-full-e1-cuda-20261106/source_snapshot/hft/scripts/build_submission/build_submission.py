import json

import hydra
from omegaconf import DictConfig

from hft.submission.builder import build_submission_from_config


@hydra.main(version_base="1.3", config_path="../../configs", config_name="workflow")
def main(cfg: DictConfig):
    print(json.dumps(build_submission_from_config(cfg)))


if __name__ == "__main__":
    main()
