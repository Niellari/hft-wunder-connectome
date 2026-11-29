import sys,json
from pathlib import Path
from dataclasses import asdict
sys.path.insert(0,str(Path(__file__).resolve().parent/'source_snapshot'))
from omegaconf import OmegaConf
from hft.models.training import TrainingConfig
cfg=TrainingConfig.from_config(OmegaConf.create({'loss':{'name':'weighted_mse'}}))
assert type(cfg.loss) is dict, type(cfg.loss)
assert json.loads(json.dumps(asdict(cfg),allow_nan=False))['loss']=={'name':'weighted_mse'}
print('PASS: Hydra loss is a plain serializable dict')
