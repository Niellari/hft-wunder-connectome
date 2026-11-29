from pathlib import Path
import sys, numpy as np
from omegaconf import OmegaConf
from hft.models import load_model
root=Path.cwd();sys.path.insert(0,str(root/'tests'));import boosting_reference as ref
p=root/'outputs/boosting-v2-v3-integration-20261106'
model=load_model(p/'v2/artifact'); raw=np.load(p/'real_probe.npy')
actual=model.create_feature_state().transform(raw)
expected=ref.b252(raw,list(OmegaConf.load(root/'src/hft/configs/models/boosting/v1.yaml').feature_names),model.feature_parameters)
np.testing.assert_allclose(actual,expected,atol=1e-6,rtol=1e-5)
print('full real batch: pass',float(np.max(np.abs(actual-expected))))
