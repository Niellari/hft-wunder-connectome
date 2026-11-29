"""Stage explicit logical snapshots; leave working files intact."""
from pathlib import Path
import subprocess,sys,re

def git(*args,input=None):
 return subprocess.check_output(['git',*args],input=input,text=True)
def head(path):return git('show','HEAD:'+path)
def work(path):return Path(path).read_text()
def stage(path,content=None):
 if content is None:
  subprocess.run(['git','add','--',path],check=True);return
 blob=git('hash-object','-w','--stdin',input=content).strip()
 subprocess.run(['git','update-index','--add','--cacheinfo','100644,'+blob+','+path],check=True)
def section(text,start,end):return text[text.index(start):text.index(end,text.index(start))]
def docs_pair(slug):
 for kind,suffix in (('plans',''),('specs','-design')):
  stage(f'docs/superpowers/{kind}/{slug}{suffix}.md')
def insert_doc(block,before):
 p='docs/model_workflows.md';s=head(p);assert block not in s;s=s.replace(before,block+before,1);stage(p,s)
def insert_readme(block):
 p='README.md';s=head(p);s=s.replace('Реализован общий контракт',block+'Реализован общий контракт',1);stage(p,s)
def log_prepend(block):
 p='CHANGELOG.md';s=head(p);s=s.replace('# История изменений\n\n','# История изменений\n\n'+block,1);stage(p,s)

assert not git('diff','--cached','--name-only').strip(),'index must be empty'
group=int(sys.argv[1]);ch=work('CHANGELOG.md');docs=work('docs/model_workflows.md');readme=work('README.md')
if group==1:
 stage('src/hft/models/training.py');stage('tests/test_training.py');docs_pair('2026-11-05-deferred-reporting')
 insert_doc(section(docs,'### Отчётность при обучении на CUDA','### Прогресс обучения PyTorch'),'### Прогресс обучения PyTorch')
 insert_readme(section(readme,'CUDA-обучение GRU','Для DeepLOB способ'))
 p='CHANGELOG.md';s=head(p);block=section(ch,'- Общий recurrent helper','- DeepLOB поддерживает');s=s.replace('## 2026-11-05\n\n','## 2026-11-05\n\n'+block,1);stage(p,s)
elif group==2:
 p='src/hft/models/deeplob.py';s=work(p)
 s=s[:s.index('class _ZeroInitializedLinear')]+s[s.index('class _CausalConv'):]
 s=s.replace('        use_fast_head: bool = False,\n        fast_head_hidden_size: int = 32,\n','')
 s=s.replace('            ("fast_head_hidden_size", fast_head_hidden_size),\n','')
 s=s.replace('        if type(use_fast_head) is not bool:\n            raise ValueError("use_fast_head must be boolean")\n','')
 a=s.index('        self.fast_head = (');b=s.index('        self._cache_shapes',a);s=s[:a]+s[b:]
 s=s.replace('''        prediction = self.head(output)
        if self.fast_head is not None:
            prediction = prediction + self.fast_head(inception)
        return prediction, next_state + (h, c)''','''        return self.head(output), next_state + (h, c)''')
 s=s.replace('            use_fast_head=use_fast_head,\n            fast_head_hidden_size=fast_head_hidden_size,\n','')
 a=s.index('        if use_fast_head:\n');b=s.index('        super().__init__',a);s=s[:a]+s[b:]
 assert 'fast_head' not in s;compile(s,p,'exec');stage(p,s)
 p='src/hft/configs/models/deeplob/base.yaml';s=work(p);s=s[:s.index('# Add a zero-initialized')].rstrip()+'\n';stage(p,s)
 p='src/hft/scripts/workflows.py';s=work(p)
 a=s.index('from hft.models import (');b=s.index('\n\n',a)
 s=s[:a]+'from hft.models import BaseModel, DeepLOBModel, PyTorchModel, TrainingConfig, load_model'+s[b:]
 s=s.replace('''        training=(
            BoostingTrainingConfig.from_config(cfg.training)
            if isinstance(model, XGBoostModel)
            else TrainingConfig.from_config(cfg.training)
        ),''','''        training=TrainingConfig.from_config(cfg.training),''')
 assert 'XGBoost' not in s;compile(s,p,'exec');stage(p,s)
 stage('tests/test_deeplob_compile.py');docs_pair('2026-11-05-deeplob-feature-compile')
 insert_doc(section(docs,'### Компиляция дополнительных признаков','### Настройка архитектуры'),'### Настройка архитектуры')
 insert_readme(section(readme,'Для DeepLOB способ','Пресет DeepLOB `v6`'))
 p='CHANGELOG.md';s=head(p);s=s.replace('- Валидация GRU и DeepLOB',section(ch,'- DeepLOB поддерживает','- Валидация GRU и DeepLOB')+'- Валидация GRU и DeepLOB',1);stage(p,s)
elif group==3:
 for p in ('src/hft/models/deeplob.py','src/hft/configs/models/deeplob/base.yaml','src/hft/configs/models/deeplob/v6.yaml','tests/test_deeplob_v6.py','tests/test_deeplob_export.py'):stage(p)
 docs_pair('2026-11-06-deeplob-v6')
 p='docs/model_workflows.md';s=head(p);s=s.replace('### Обучение на GPU',section(docs,'### Прямой путь к прогнозу v6','### Обучение на GPU')+'### Обучение на GPU',1)
 marker='| v5 | 94 | 93 738 | 7 |';s=s.replace(marker,marker+'\n| v6 | 94 | 97 420 | 7 |',1);stage(p,s)
 insert_readme(section(readme,'Пресет DeepLOB `v6`','Реализован общий контракт'))
 log_prepend(section(ch,'## 2026-11-06 — DeepLOB v6','## 2026-11-05 — семейство бустингов'))
elif group==4:
 for p in ('pyproject.toml','uv.lock','src/hft/models/__init__.py','src/hft/models/base.py','src/hft/models/artifacts.py','src/hft/models/boosting.py','src/hft/scripts/workflows.py','src/hft/submission/builder.py','src/hft/submission/check_runtime.py','src/hft/submission/export.py','src/hft/submission/runtime.py','src/hft/configs/models/boosting/base.yaml','src/hft/configs/models/boosting/v1.yaml','src/hft/configs/models/boosting/v2.yaml','src/hft/configs/models/boosting/v3.yaml','src/hft/configs/training/boosting.yaml','tests/test_boosting.py','tests/boosting_reference.py','model_registry/README.md','model_registry/dashboard_template.html','README.md','docs/model_workflows.md'):stage(p)
 for slug in ('2026-11-05-xgboost-family','2026-11-06-boosting-v2-v3'):docs_pair(slug)
 # Dashboard runtime support without including the v4 result payload until data commit.
 p='model_registry/index.html';s=head(p);before="base+'weights.pt'";after="base+(r.weights||'weights.pt')";assert before in s;s=s.replace(before,after,1);stage(p,s)
 p='CHANGELOG.md';s=head(p);s=s.replace('## 2026-11-05\n',section(ch,'## 2026-11-05 — семейство бустингов','## 2026-11-05\n')+'## 2026-11-05\n',1)
 s=s.replace('# История изменений\n\n','# История изменений\n\n'+section(ch,'## 2026-11-06 — XGBoost v2 и v3','## 2026-11-06 — DeepLOB v6'),1);stage(p,s)
elif group==5:
 stage('model_registry/index.html')
 for p in Path('model_registry/models/deeplob-v4-full-e1-cuda-20261105').rglob('*'):
  if p.is_file():stage(str(p))
elif group==6:
 for slug in ('2026-11-05-configurable-training-loss','2026-11-05-grouped-validation'):docs_pair(slug)
else:raise ValueError(group)
print(git('diff','--cached','--stat'))
subprocess.run(['git','diff','--cached','--check'],check=True)
