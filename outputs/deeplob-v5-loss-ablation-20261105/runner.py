import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[key]='4'
import sys,json,time,inspect,hashlib,traceback
from pathlib import Path
RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN/'source_snapshot'))
import numpy as np
import torch
import pyarrow as pa
from losses import objective,selftest
from hft.models import load_model
from hft.models import training,deeplob
from hft.models.artifacts import save_model
from hft.data.datasets import SequenceDataset
from hft.evaluation.evaluator import evaluate
from hft.utils import GlobalAccumulator
cfg=json.loads((RUN/'config.json').read_text())
ROOT=Path(cfg['project_root'])
torch.set_num_threads(4)
torch.set_num_interop_threads(2)
pa.set_cpu_count(4); pa.set_io_thread_count(2)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
torch.use_deterministic_algorithms(True)

def write(name,value):
    path=RUN/name
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temp.replace(path)
def status(**kw):
    value=dict(updated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),pid=os.getpid(),**kw)
    write('status.json',value); print(json.dumps(value),flush=True)

def moments(acc):
    w=acc.weight
    return np.stack([w,w*acc.mean_y,w*acc.mean_p,acc.m2_y+w*acc.mean_y**2,acc.m2_p+w*acc.mean_p**2,acc.cross+w*acc.mean_y*acc.mean_p])
def score(m):
    w,sy,sp,syy,spp,syp=m
    vy=np.maximum(0,syy-sy*sy/np.maximum(w,1e-20))
    vp=np.maximum(0,spp-sp*sp/np.maximum(w,1e-20))
    cov=syp-sy*sp/np.maximum(w,1e-20)
    return float(np.clip(cov/np.maximum(np.sqrt(vy*vp),1e-20),-1,1).mean())

class Tracked:
    def __init__(self,model,selection,variant):
        self.model=model; self.selection=selection; self.variant=variant
        self.held=GlobalAccumulator(); self.records=[]
    def predict(self,data):
        for i,out in enumerate(self.model.predict(data),1):
            b=out.sequence; mask=b.need_prediction & b.is_scored
            acc=GlobalAccumulator(); acc.add(b.targets,out.predictions,mask)
            self.records.append(dict(seq_ix=int(b.seq_ix),moments=moments(acc).tolist()))
            if b.seq_ix not in self.selection:
                self.held.add(b.targets,out.predictions,mask)
            if i%100==0:
                status(phase='full_validation',variant=self.variant,done=i,total=1873)
            yield out

def main():
    selftest()
    train=SequenceDataset(ROOT/'data/train.parquet').sample(cfg['train_batches'],cfg['train_seed'])
    valid=SequenceDataset(ROOT/'data/valid.parquet',mask_path=ROOT/'data/valid_mask.parquet')
    screen=valid.sample(cfg['selection_batches'],cfg['selection_seed'])
    write('manifest.json',dict(train=train.describe(),selection=screen.describe(),validation=valid.describe(),torch=torch.__version__,cuda=torch.version.cuda))
    source=inspect.getsource(training.fit_recurrent_batch)
    old='loss = (output[selected] - target[selected]).square().mean()'
    assert source.count(old)==1
    adapted=source.replace(old,'loss = experiment_loss(output[selected], target[selected])')
    (RUN/'adapted_recipe.py').write_text(adapted)
    results=dict(config=cfg,variants={},parent_full_wp=0.6385706222200029)
    config=training.TrainingConfig(**cfg['training'])
    parent_hash=None
    for variant in cfg['variants']:
        start=time.monotonic(); status(phase='loading',variant=variant)
        model=load_model(Path(cfg['parent_checkpoint']))
        model.feature_compile='off'; model.network.to('cuda'); model.network.train()
        digest=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.network.state_dict().values())).hexdigest()
        if parent_hash is None: parent_hash=digest
        assert digest==parent_hash
        optimizer=torch.optim.AdamW(model.network.parameters(),lr=config.learning_rate,weight_decay=config.weight_decay)
        training._restore_resume_payload(model._resume_payload,model.network,optimizer,torch.device('cuda'))
        initial_steps=sorted({int(v['step'].item()) for v in optimizer.state.values()})
        ns=dict(vars(training)); ns['experiment_loss']=lambda p,y:objective(p,y,variant)
        exec(compile(adapted,str(RUN/'adapted_recipe.py'),'exec'),ns)
        deeplob.fit_recurrent_batch=ns['fit_recurrent_batch']
        totals=dict(loss_total=0.,elements=0,updates=0,clipped_updates=0)
        seen=0
        for group in training.iter_training_groups(train,config.batch_size):
            outcome=model.fit_batch(group,optimizer=optimizer,training=config,collect_predictions=False,epoch=2)
            stats=outcome.statistics
            for key in totals: totals[key]+=getattr(stats,key)
            seen+=len(group)
            status(phase='training',variant=variant,done=seen,total=cfg['train_batches'],seconds=time.monotonic()-start)
        final_steps=sorted({int(v['step'].item()) for v in optimizer.state.values()})
        train_seconds=time.monotonic()-start
        model.fitted=True; model.network.eval(); model.history=[]; model.selected_epoch=None
        model.validation_history=[]
        model.resolved_config=dict(model=model.architecture,training=cfg['training'],experiment=dict(loss=variant,parent_checkpoint=cfg['parent_checkpoint'],parent_complete_epochs=1,additional_train_batches=seen,train_sequence_ids=list(train.sequence_ids),feature_compile='off',full_second_epoch=False))
        model._resume_payload=None; model._resume_state=None; model._resume_best_weights=None
        status(phase='selection_validation',variant=variant)
        report=evaluate(model,screen,split='valid',artifact=str(RUN/variant/'artifact'))
        save_model(model,RUN/variant/'artifact',validation_report=report)
        results['variants'][variant]=dict(selection=report,train_seconds=train_seconds,initial_weights_sha256=digest,initial_optimizer_steps=initial_steps,final_optimizer_steps=final_steps,training_statistics=totals)
        write('results.json',results)
        del model,optimizer,outcome,group
        import gc
        gc.collect(); torch.cuda.empty_cache()
    alternative=max((v for v in cfg['variants'] if v!='mse'),key=lambda v:results['variants'][v]['selection']['weighted_pearson'])
    results['selected_alternative']=alternative
    record_sets={}
    for variant in ['mse',alternative]:
        status(phase='full_validation',variant=variant,done=0,total=len(valid.sequence_ids))
        model=load_model(RUN/variant/'artifact'); model.feature_compile='off'; model.network.to('cuda'); model.network.eval()
        proxy=Tracked(model,set(screen.sequence_ids),variant)
        report=evaluate(proxy,valid,split='valid',artifact=str(RUN/variant/'validated-artifact'))
        raw=np.array([r['moments'] for r in proxy.records])
        assert abs(score(raw.sum(0))-report['weighted_pearson'])<1e-10
        held=proxy.held.result()
        record_sets[variant]={r['seq_ix']:np.array(r['moments']) for r in proxy.records if r['seq_ix'] not in set(screen.sequence_ids)}
        write(variant+'/validation_moments.json',proxy.records)
        results['variants'][variant].update(full=report,heldout=held)
        save_model(model,RUN/variant/'validated-artifact',full_validation_report=report)
        write('results.json',results)
        del model,proxy
        gc.collect();torch.cuda.empty_cache()
    ids=list(record_sets['mse'])
    control=np.array([record_sets['mse'][i] for i in ids]); alt=np.array([record_sets[alternative][i] for i in ids])
    rng=np.random.default_rng(cfg['bootstrap_seed']); deltas=[]
    for _ in range(cfg['bootstrap_repetitions']):
        ix=rng.integers(0,len(ids),len(ids))
        deltas.append(score(alt[ix].sum(0))-score(control[ix].sum(0)))
    results['paired_heldout_bootstrap']=dict(repetitions=len(deltas),resampling_unit='complete sequence',delta=score(alt.sum(0))-score(control.sum(0)),ci95=np.quantile(deltas,[.025,.975]).tolist())
    write('results.json',results)
    lines=['# DeepLOB v5: сравнение функций потерь','', 'Короткое дообучение от одинакового checkpoint после одной эпохи; 1024 train-последовательности, одинаковые AdamW/RNG и шаги. Это не обучение с нуля и не полная вторая эпоха.','', '| Loss | WP: отбор (256) | WP: вся validation (1873) | WP: остаток (1617) | Дообучение, с |','|---|---:|---:|---:|---:|']
    for variant,r in results['variants'].items():
        full=r.get('full',{}).get('weighted_pearson'); held=r.get('heldout',{}).get('weighted_pearson')
        lines.append(f"| {variant} | {r['selection']['weighted_pearson']:.8f} | {full if full is not None else '—'} | {held if held is not None else '—'} | {r['train_seconds']:.1f} |")
    lines+=['',f"Лучшая альтернатива по отбору: {alternative}.",f"Парный bootstrap разницы WP на остатке validation: {results['paired_heldout_bootstrap']}.",'','Исходная v5, полная validation: 0.6385706222200029. Основное сравнение — с одинаково дообученной MSE, а не только с исходной моделью.','', 'Формулы: weighted MSE — веса abs(clip(y,-2,2)), нормировка отдельно по каждому таргету, остаток p-y без clipping; смеси — обычный MSE + 0.1/0.5*(1-rho), rho взвешенная корреляция внутри обучающего чанка с clipping y,p. Официальный WP считается глобально, без усреднения корреляций последовательностей.','', 'Все варианты используют frozen source_snapshot, CUDA FP32, TF32 off, feature_compile off. Исходные веса и общий код проекта не менялись. Артефакты для полной validation: <variant>/validated-artifact/.']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    status(phase='complete',alternative=alternative,bootstrap=results['paired_heldout_bootstrap'])

if __name__=='__main__':
    try: main()
    except BaseException as exc:
        status(phase='failed',error=repr(exc));traceback.print_exc();raise
