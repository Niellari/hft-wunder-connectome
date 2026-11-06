"""H13: compare non-overlap and dense-overlap R/V sampling arms."""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
import yaml

ROOT=Path(__file__).resolve().parents[2]
CFG_PATH=ROOT/'notebooks/configs/h13_overlap_rv_sensitivity.yaml'
CFG=yaml.safe_load(CFG_PATH.read_text())
DATA=ROOT/CFG['data']['path']; OUT=ROOT/CFG['output']['directory']; OUT.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location('h8',ROOT/CFG['cache']['h8_runner']); h8=importlib.util.module_from_spec(spec); spec.loader.exec_module(h8)
N=CFG['data']['expected_row_groups']; NW=200; ROWS=CFG['data']['rows_per_sequence']; W=CFG['data']['window_rows']
FIELDS=[f'i{i}_dv{j}' for i in (0,1) for j in range(4)]
SEED=CFG['experiment']['seed']; K=2; NTRAIN_SEQ=CFG['fit']['train_sequences']; PER=CFG['fit']['windows_per_sequence']


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()


def read_group(pf,g):
    t=pf.read_row_group(int(g),columns=FIELDS,use_threads=True)
    x=np.column_stack([t[c].to_numpy(zero_copy_only=False) for c in FIELDS]).astype(np.float64)
    assert x.shape==(ROWS,8) and np.isfinite(x).all()
    return x


def rv_from_windows(windows,scales):
    """R,V for windows shaped [n,8,100], using H7 transition definitions."""
    d=np.diff(windows,axis=2).transpose(0,2,1).reshape(len(windows),W-1,2,4)
    changed=np.any(d!=0,axis=3).mean(axis=1)
    z=d/np.asarray(scales,dtype=float).reshape(1,1,2,4)
    v=np.sqrt(np.sum(z*z,axis=3)).mean(axis=1)
    return np.column_stack([changed[:,0],v[:,0],changed[:,1],v[:,1]])


def rolling_features_for_endpoints(x,endpoints,scales):
    ends=np.asarray(endpoints,dtype=np.int64)
    assert np.all((ends>=99)&(ends<ROWS)), 'rolling endpoint out of source row group'
    view=np.lib.stride_tricks.sliding_window_view(x,W,axis=0) # endpoint t maps to view[t-99]
    windows=view[ends-(W-1)]
    return rv_from_windows(windows,scales)


def sample_ids(ids,seq,seed,per,max_seq=100):
    rng=np.random.default_rng(seed); unique=np.unique(seq[ids])
    chosen=rng.choice(unique,size=min(max_seq,len(unique)),replace=False); pieces=[]
    for sid in chosen:
        rows=ids[seq[ids]==sid]
        pieces.extend(rng.choice(rows,size=min(per,len(rows)),replace=False).tolist())
    return np.asarray(pieces,dtype=np.int64),chosen


def training_windows(train_ids,seq,seed):
    # Matches H12 deterministic selection: 100 groups × 50 distinct non-overlap windows.
    ids,groups=sample_ids(train_ids,seq,seed,PER,NTRAIN_SEQ)
    assert len(ids)==NTRAIN_SEQ*PER
    return ids,groups


def run_starts(groups,seed,length):
    rng=np.random.default_rng(seed)
    high=ROWS-length+1 # exclusive; endpoint starts range 99..ROWS-length
    return {int(g):int(rng.integers(99,high)) for g in groups}


def overlap_features(pf,groups,starts,scales,length):
    out=[]; ids=[]
    for g in groups:
        start=starts[int(g)]; endpoints=np.arange(start,start+length,dtype=np.int64)
        x=read_group(pf,g); out.append(rv_from_windows(np.lib.stride_tricks.sliding_window_view(x,W,axis=0)[endpoints-99],scales))
        ids.extend((int(g),int(t)) for t in endpoints)
    return np.vstack(out),ids


def fit_model(Xref,Xarm,scales,seed,arm,split,unit,fit_ids,overlap_ids,params):
    mean=Xref.mean(axis=0); std=Xref.std(axis=0,ddof=0)
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    std=np.where(std>0,std,1.)
    Zref=(Xref-mean)/std; Zarm=(Xarm-mean)/std
    D=cdist(Zarm,Zarm,metric='euclidean')
    med,labels,loss=h8.kmedoids(D,K,seed,starts=3,max_iter=30)
    model={'mean':mean,'std':std,'medoid_z':Zarm[med].copy(),'medoid_raw':Xarm[med].copy(),'medoid_pos':med.copy(),'fit_loss':loss,
           'rms_scales':np.asarray(scales).copy(),'seed':seed,'arm':arm,'split':split,'unit':unit,'fit_ids':fit_ids,'overlap_ids':overlap_ids}
    params.append({'model_id':f'{split}_{unit}_{arm}','split':split,'unit':unit,'arm':arm,'feature_order':['R','V'],
                   'rms_scales_for_v':np.asarray(scales).tolist(),'train_mean':mean.tolist(),'train_std':std.tolist(),
                   'medoids_raw_rv':Xarm[med].tolist(),'medoids_standardized':Zarm[med].tolist(),
                   'medoid_training_positions':med.astype(int).tolist(),'distance':'Euclidean on z=(R,V - reference_mean)/reference_std',
                   'k':2,'label_convention':'label equals nearest medoid column index; IDs are arbitrary',
                   'seed':int(seed),'restarts':3,'max_iterations':30})
    return model


def predict(model,X):
    Z=(np.asarray(X,dtype=float)-model['mean'])/model['std']
    D=cdist(Z,model['medoid_z'],metric='euclidean')
    return D.argmin(axis=1).astype(np.int8),D.min(axis=1),Z


def label_map(reference,other):
    c=np.zeros((2,2),dtype=np.int64)
    np.add.at(c,(reference.astype(int),other.astype(int)),1)
    r,col=linear_sum_assignment(-c)
    mapping={int(j):int(i) for i,j in zip(r,col)}
    aligned=np.asarray([mapping[int(x)] for x in other],dtype=np.int8)
    return mapping,aligned


def sil(Z,labels):
    if len(np.unique(labels))<2: return None
    return float(silhouette_score(cdist(Z,Z),labels,metric='precomputed'))


def evaluation_row(split,fold,unit,scope,arm,X,labels,dist,Zsample,labels_sample):
    counts=np.bincount(labels,minlength=2); share=counts/counts.sum()
    return {'split':split,'fold':fold,'unit':unit,'eval_scope':scope,'arm':arm,'n_eval':len(labels),
            'cluster0_share':float(share[0]),'cluster1_share':float(share[1]),
            'nearest_medoid_mean':float(np.mean(dist)),'nearest_medoid_median':float(np.median(dist)),
            'silhouette_sample':sil(Zsample,labels_sample)}


def write_csv(path,rows):
    if not rows: return
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def add_manifest(rows,scope,fold,arm,object_type,objects):
    for item in objects:
        if isinstance(item,tuple): group,index=item
        else: group,index=int(item)//NW,int(item)%NW
        rows.append({'scope':scope,'fold':fold,'arm':arm,'object_type':object_type,'row_group_index':int(group),'window_index_or_endpoint':int(index)})


def build_ab_feature_cache(pf,scales_ab):
    path=OUT/'_ab_rv_features.tmp.npy'
    a=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(N*NW,2,4))
    for g in range(N):
        x=read_group(pf,g).astype(np.float32).reshape(NW,W,8).transpose(0,2,1)
        for h in range(2): a[g*NW:(g+1)*NW,h,:]=rv_from_windows(np.ascontiguousarray(x),scales_ab[h])
        if (g+1)%2000==0: print(f'A/B non-overlap R/V {g+1}/{N}',flush=True)
    a.flush(); return path


def plot_fold0(unit,raw,labels_ref,labels_overlap,map_overlap,model_ref,model_overlap,path):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True,sharey=True)
    qlo=np.quantile(raw,.01,axis=0); qhi=np.quantile(raw,.99,axis=0); pad=.08*(qhi-qlo+1e-12)
    gx=np.linspace(qlo[0]-pad[0],qhi[0]+pad[0],120); gy=np.linspace(qlo[1]-pad[1],qhi[1]+pad[1],120); xx,yy=np.meshgrid(gx,gy); grid=np.column_stack([xx.ravel(),yy.ravel()])
    palette={0:'#3b5ba9',1:'#b33b32'}
    for ax,arm,model,labs in ((axes[0],'non-overlap',model_ref,labels_ref),(axes[1],'overlap',model_overlap,labels_overlap)):
        zgrid=(grid-model['mean'])/model['std']; raw_pred=cdist(zgrid,model['medoid_z']).argmin(1)
        aligned_grid=raw_pred if arm=='non-overlap' else np.asarray([map_overlap[int(x)] for x in raw_pred])
        pred=aligned_grid.reshape(xx.shape)
        ax.contourf(xx,yy,pred,levels=[-.5,.5,1.5],colors=[palette[0],palette[1]],alpha=.20)
        ax.contour(xx,yy,pred,levels=[.5],colors='#374151',linewidths=1.1)
        aligned=labs if arm=='non-overlap' else np.asarray([map_overlap[int(x)] for x in labs])
        ax.scatter(raw[:,0],raw[:,1],c=aligned,cmap='coolwarm',vmin=0,vmax=1,s=10,alpha=.68,edgecolors='none')
        med=model['medoid_raw']
        for label,point in enumerate(med):
            shown=label if arm=='non-overlap' else map_overlap[label]
            ax.scatter(point[0],point[1],marker='X',s=105,c=palette[shown],edgecolor='white',linewidth=.8)
        ax.set_title(f'{unit}: {arm} train')
        ax.set_xlabel('R'); ax.grid(alpha=.15)
    axes[0].set_ylabel('V'); fig.suptitle('Same rolling heldout R/V points; overlap labels aligned on primary test')
    fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=150,bbox_inches='tight'); plt.close(fig)


def main():
    started=time.time(); source_hash=sha(DATA); assert source_hash==CFG['data']['expected_sha256']
    pf=pq.ParquetFile(DATA); assert pf.metadata.num_row_groups==N
    h8_summary=json.loads((ROOT/CFG['cache']['h8_summary']).read_text())
    h8_scales=np.load(ROOT/CFG['cache']['h8_scales'])
    assert h8_scales.shape==(5,8)
    assert h8_summary['source_sha256_before']==source_hash and h8_summary['source_sha256_after']==source_hash
    h12_summary=json.loads((ROOT/CFG['cache']['h12_summary']).read_text())
    assert h12_summary['source_sha256']==source_hash and h12_summary['status']=='complete'
    scales_ab=np.asarray(h12_summary['split_rms_scales_A_B'],dtype=float)
    assert scales_ab.shape==(2,8) and np.isfinite(scales_ab).all() and (scales_ab>0).all()
    group=np.arange(N,dtype=np.int64); group_fold=group%5
    gcount=np.bincount(group_fold,minlength=5); expected=np.full(5,N//5); expected[:N%5]+=1
    assert np.array_equal(gcount,expected), (gcount,expected)
    fold=np.repeat(group_fold,NW); seq=np.repeat(group.astype(np.int32),NW); ids_all=np.arange(N*NW)
    rv=np.load(ROOT/CFG['cache']['h8_rv'],mmap_mode='r'); assert rv.shape==(6,N*NW,4)
    ab_path=build_ab_feature_cache(pf,scales_ab); ab=np.load(ab_path,mmap_mode='r')
    print('H13 A/B features ready; starting paired CV',flush=True)

    cv_rows=[]; agree_rows=[]; manifest=[]; model_params=[]; saved_models={}; rolling_store={}
    for f in range(5):
        train_ids=np.flatnonzero(fold!=f); test_ids=np.flatnonzero(fold==f)
        fit_ids,fit_groups=training_windows(train_ids,seq,SEED+f)
        starts=run_starts(fit_groups,SEED+10000+f,50)
        ov4,ov_keys=overlap_features(pf,fit_groups,starts,h8_scales[f],50)
        add_manifest(manifest,'cv',f,'nonoverlap','train_nonoverlap',fit_ids)
        add_manifest(manifest,'cv',f,'overlap','train_overlap',ov_keys)
        eval_ids,eval_groups=sample_ids(test_ids,seq,SEED+100+f,10,100)
        add_manifest(manifest,'cv',f,'shared','primary_silhouette_sample',eval_ids)
        rng=np.random.default_rng(SEED+500+f); held_groups=np.unique(seq[test_ids]); roll_groups=rng.choice(held_groups,size=100,replace=False)
        roll_starts=run_starts(roll_groups,SEED+600+f,10)
        roll_X=[]; roll_keys=[]; roll_raw_by_unit=[]
        for g in roll_groups:
            x=read_group(pf,g); endpoints=np.arange(roll_starts[int(g)],roll_starts[int(g)]+10)
            roll_X.append(rolling_features_for_endpoints(x,endpoints,h8_scales[f])); roll_keys.extend((int(g),int(t)) for t in endpoints)
        roll4=np.vstack(roll_X)
        add_manifest(manifest,'cv',f,'shared','rolling_silhouette_sample',roll_keys)
        unit_preds={}; unit_models={}
        for u in range(2):
            Xall=np.asarray(rv[f,:,2*u:2*u+2],dtype=float)
            Xref=Xall[fit_ids]; Xov=ov4[:,2*u:2*u+2]
            scales=h8_scales[f,4*u:4*u+4]
            seed=SEED+f
            non=fit_model(Xref,Xref,scales,seed,'nonoverlap',f'f{f}',f'i{u}',fit_ids,[],model_params)
            over=fit_model(Xref,Xov,scales,seed,'overlap',f'f{f}',f'i{u}',fit_ids,ov_keys,model_params)
            unit_models[u]=(non,over); saved_models[(f,u)]=(non,over)
            Xt=Xall[test_ids]; predn,dn,Zn=predict(non,Xt); predo,do,Zo=predict(over,Xt)
            ev_pos=np.searchsorted(test_ids,eval_ids); Zsil=Zn[ev_pos]
            pns=predn[ev_pos]; pos=predo[ev_pos]
            for arm,model,lab,dist in [('nonoverlap',non,predn,dn),('overlap',over,predo,do)]:
                labsil=pns if arm=='nonoverlap' else pos
                cv_rows.append(evaluation_row('cv',f,f'i{u}','nonoverlap',arm,Xt,lab,dist,Zsil,labsil))
            mapping,aligned=label_map(predn,predo)
            agree_rows.append({'split':'cv','fold':f,'unit':f'i{u}','eval_scope':'nonoverlap','ari':float(adjusted_rand_score(predn,predo)),
                               'nmi':float(normalized_mutual_info_score(predn,predo)),'aligned_disagreement':float(np.mean(aligned!=predn)),
                               'overlap_label0_to_nonoverlap':mapping[0],'overlap_label1_to_nonoverlap':mapping[1]})
            Xroll=roll4[:,2*u:2*u+2]; pn, dnroll, Zroll=predict(non,Xroll); po,doroll,_=predict(over,Xroll)
            # The label matching is fixed on the primary heldout non-overlap set and reused here.
            aligned_roll=np.asarray([mapping[int(x)] for x in po],dtype=np.int8)
            for arm,model,lab,dist in [('nonoverlap',non,pn,dnroll),('overlap',over,po,doroll)]:
                cv_rows.append(evaluation_row('cv',f,f'i{u}','rolling_100x10',arm,Xroll,lab,dist,Zroll,lab))
            agree_rows.append({'split':'cv','fold':f,'unit':f'i{u}','eval_scope':'rolling_100x10','ari':float(adjusted_rand_score(pn,po)),
                               'nmi':float(normalized_mutual_info_score(pn,po)),'aligned_disagreement_reusing_primary_map':float(np.mean(aligned_roll!=pn)),
                               'overlap_label0_to_nonoverlap':mapping[0],'overlap_label1_to_nonoverlap':mapping[1]})
            unit_preds[u]=(predn,predo,pn,po,mapping)
            if f==0:
                rolling_store[u]=(Xroll,pn,po,mapping,non,over)
        for u in range(2):
            if f==0:
                Xroll,pn,po,mapping,non,over=rolling_store[u]
                plot_fold0(f'i{u}',Xroll,pn,po,mapping,non,over,OUT/'figures'/f'cv_fold0_i{u}_rolling_boundaries.png')
        print(f'CV fold {f+1}/5 complete',flush=True)

    # A→B: same 5,000-object budgets and shared train-only transform within each half.
    A_groups=np.arange(0,5303,dtype=np.int64); B_groups=np.arange(5303,N,dtype=np.int64)
    A_ids=(A_groups[:,None]*NW+np.arange(NW)).reshape(-1); B_ids=(B_groups[:,None]*NW+np.arange(NW)).reshape(-1)
    ab_rows=[]; ab_agree=[]; ab_models={}
    for half_name,train_groups,feature_half,seed_offset in [('A',A_groups,0,2000),('B',B_groups,1,3000)]:
        train_ids=(train_groups[:,None]*NW+np.arange(NW)).reshape(-1)
        fit_ids,chosen=training_windows(train_ids,seq,SEED+seed_offset)
        starts=run_starts(chosen,SEED+12000+seed_offset,50)
        ov4,ov_keys=overlap_features(pf,chosen,starts,scales_ab[feature_half],50)
        add_manifest(manifest,f'ab_{half_name}',None,'nonoverlap',f'{half_name}_train_nonoverlap',fit_ids)
        add_manifest(manifest,f'ab_{half_name}',None,'overlap',f'{half_name}_train_overlap',ov_keys)
        for u in range(2):
            Xref=np.asarray(ab[fit_ids,feature_half,2*u:2*u+2],dtype=float)
            Xov=ov4[:,2*u:2*u+2]; scale=scales_ab[feature_half,4*u:4*u+4]
            models={}
            for arm,Xarm in [('nonoverlap',Xref),('overlap',Xov)]:
                model=fit_model(Xref,Xarm,scale,SEED+21000+feature_half*10+u,arm,f'ab_{half_name}',f'i{u}',fit_ids,ov_keys if arm=='overlap' else [],model_params)
                models[arm]=model
                Xtest=np.asarray(ab[B_ids,feature_half,2*u:2*u+2],dtype=float)
                lab,dist,_=predict(model,Xtest); cnt=np.bincount(lab,minlength=2)/len(lab)
                ab_rows.append({'training_half':half_name,'unit':f'i{u}','arm':arm,'eval_scope':'full_B_nonoverlap',
                                'n_eval':len(lab),'cluster0_share':float(cnt[0]),'cluster1_share':float(cnt[1]),
                                'nearest_medoid_mean':float(dist.mean()),'nearest_medoid_median':float(np.median(dist))})
            ab_models[(half_name,u)]=models
        print(f'A/B half {half_name} model fits complete',flush=True)
    # Transfer comparisons use each model's own training-half scales/transform on the same B row windows.
    for u in range(2):
        labels={}
        for half,scale_index in (('A',0),('B',1)):
            Xtest=np.asarray(ab[B_ids,scale_index,2*u:2*u+2],dtype=float)
            for arm in ('nonoverlap','overlap'):
                labels[(half,arm)]=predict(ab_models[(half,u)][arm],Xtest)[0]
        for arm in ('nonoverlap','overlap'):
            ari=float(adjusted_rand_score(labels[('A',arm)],labels[('B',arm)]))
            nmi=float(normalized_mutual_info_score(labels[('A',arm)],labels[('B',arm)]))
            ab_agree.append({'unit':f'i{u}','comparison':f'A_{arm}_vs_B_{arm}_local_reference','ari':ari,'nmi':nmi,
                             'reference_note':'B-local fit scored on same B windows; exact fit objects are included for nonoverlap, overlap fit shares B groups/rows but uses different windows'})
        mapping,aligned=label_map(labels[('A','nonoverlap')],labels[('A','overlap')])
        ab_agree.append({'unit':f'i{u}','comparison':'A_overlap_vs_A_nonoverlap_on_B',
                         'ari':float(adjusted_rand_score(labels[('A','nonoverlap')],labels[('A','overlap')])),
                         'nmi':float(normalized_mutual_info_score(labels[('A','nonoverlap')],labels[('A','overlap')])),
                         'aligned_disagreement':float(np.mean(aligned!=labels[('A','nonoverlap')])),
                         'overlap_label0_to_nonoverlap':mapping[0],'overlap_label1_to_nonoverlap':mapping[1],
                         'reference_note':'same B non-overlap objects, using each A model’s own saved transform'})
    write_csv(OUT/'cv_metrics.csv',cv_rows); write_csv(OUT/'cv_arm_agreement.csv',agree_rows)
    write_csv(OUT/'ab_transfer_metrics.csv',ab_rows); write_csv(OUT/'ab_transfer_agreement.csv',ab_agree)
    write_csv(OUT/'sample_manifest.csv',manifest)
    (OUT/'model_parameters.json').write_text(json.dumps({'source_sha256':source_hash,'models':model_params},indent=2)+'\n')
    fold_rows=[{'fold':f,'train_row_groups':int(N-gcount[f]),'heldout_row_groups':int(gcount[f]),'train_windows_nonoverlap':int((N-gcount[f])*NW),'heldout_windows_nonoverlap':int(gcount[f]*NW)} for f in range(5)]
    write_csv(OUT/'fold_assignment_counts.csv',fold_rows)
    # The small A/B R/V cache is temporary; persisted model params are the inference artifact.
    del ab; (OUT/'_ab_rv_features.tmp.npy').unlink(missing_ok=True)
    summary={'status':'complete','source_sha256':source_hash,'source_fields_read':FIELDS,'targets_valid_is_scored_read':False,
             'runner_sha256':sha(Path(__file__)),'config_sha256':sha(CFG_PATH),'h8_scales_sha256':sha(ROOT/CFG['cache']['h8_scales']),
             'h12_summary_sha256':sha(ROOT/CFG['cache']['h12_summary']),'fold_rule':'int64(row_group_index) % 5','fold_row_group_counts':gcount.tolist(),
             'fold_window_counts':(gcount*NW).tolist(),'k':2,'fit_windows_per_arm':NTRAIN_SEQ*PER,'train_groups_shared_across_arms':True,
             'overlap_run_windows_per_group':PER,'overlap_unique_source_rows_per_group':W+PER-1,'nonoverlap_unique_rows_per_group_max':PER*W,
             'cv_rolling_sample':'100 heldout row groups × 10 consecutive endpoints; same groups/endpoints for both arms',
             'ab_split':'A rowgroups 0..5302; B 5303..10606; index halves are not chronology',
             'ab_reference_caveat':'B-local nonoverlap fit objects occur in B nonoverlap evaluation; overlap fit windows are different objects but share B groups/rows. Neither comparison is independent temporal validation.',
             'runtime_seconds':time.time()-started,'outputs':['cv_metrics.csv','cv_arm_agreement.csv','ab_transfer_metrics.csv','ab_transfer_agreement.csv','sample_manifest.csv','model_parameters.json','fold_assignment_counts.csv']}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))


def pilot():
    # Resource-only pilot: three real row groups plus cached full-fit R/V objects.
    pf=pq.ParquetFile(DATA); scales=np.load(ROOT/CFG['cache']['h8_scales'])[0]
    t0=time.time(); nwin=0
    for g in (0,5303,N-1):
        x=read_group(pf,g); ends=np.arange(99,149); f=rolling_features_for_endpoints(x,ends,scales); nwin+=len(f)
    read_seconds=time.time()-t0
    rv=np.load(ROOT/CFG['cache']['h8_rv'],mmap_mode='r'); ids=np.arange(5000); X=np.asarray(rv[0,ids,:2],float); mu=X.mean(0); sd=X.std(0); Z=(X-mu)/sd
    t1=time.time(); D=cdist(Z,Z); h8.kmedoids(D,2,SEED,starts=3,max_iter=30); fit_seconds=time.time()-t1
    test=np.asarray(rv[0,5000:429200,:2],float); t2=time.time(); cdist((test-mu)/sd,Z[:2]); assign_seconds=time.time()-t2
    print(json.dumps({'pilot_groups':[0,5303,N-1],'rolling_features':nwin,'three_group_read_and_feature_seconds':read_seconds,
                      '5000x5000_fit_seconds':fit_seconds,'424200x2_assignment_seconds':assign_seconds,
                      'projection_note':'single feature pass and one fit; full H13 multiplies fits by fold/coin/arm'} ,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--pilot',action='store_true'); args=parser.parse_args()
    pilot() if args.pilot else main()
