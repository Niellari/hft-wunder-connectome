"""H10: fresh-sample audit of the fixed W1 quantile grids against exact W1."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[2]
CONFIG_PATH=ROOT/'notebooks/configs/h10_w1_grid_audit.yaml'
CFG=yaml.safe_load(CONFIG_PATH.read_text())
H8_SCRIPT=ROOT/CFG['cache']['h8_runner'];H8_CONFIG=ROOT/CFG['cache']['h8_config'];H8_OUT=ROOT/CFG['cache']['h8_output'];H8_FULL=H8_OUT/'full_train'
H9_SCRIPT=ROOT/CFG['cache']['h9_runner'];H9_CONFIG=ROOT/CFG['cache']['h9_config'];H9_OUT=ROOT/CFG['cache']['h9_output']
DATA=ROOT/CFG['data']['path'];OUT=ROOT/CFG['output']['directory']
SEED=int(CFG['sampling']['seed']);COINS=('i0','i1');UNITS=('batch','window');KS=tuple(CFG['w1']['k_values'])
CHANNELS={'i0':slice(0,4),'i1':slice(4,8)}


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None:raise ImportError(path)
    module=importlib.util.module_from_spec(spec)
    import sys
    sys.dont_write_bytecode=True
    spec.loader.exec_module(module)
    return module


H9=load_module('h9_readonly_helpers',H9_SCRIPT)
H8=H9.H8


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def dump_json(path,payload):
    Path(path).write_text(json.dumps(payload,indent=2,sort_keys=True,allow_nan=False)+'\n')


def write_csv(path,rows):
    if not rows:Path(path).write_text('');return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def cache_paths():
    names=['full_summary.json','full_rms_scales_by_fold.npy','full_features/batch_profiles.npy','full_features/window_profiles.npy',
      'full_features/batch_rv_by_scale.npy','full_features/window_rv_by_scale.npy','full_features/batch_seq.npy',
      'full_features/window_seq.npy','full_features/batch_fold.npy','full_features/window_fold.npy','full_features/window_index.npy']
    return {n:H8_FULL/n for n in names}


def load_cache(rehash_source):
    hs=json.loads((H8_FULL/'full_summary.json').read_text())
    pilot=json.loads((H8_OUT/'pilot_summary.json').read_text())
    h9s=json.loads((H9_OUT/'full_summary.json').read_text())
    h9audit=json.loads((H9_OUT/'w1_exact_audit.json').read_text())
    assert hs['status']=='full_train_complete' and not (H8_FULL/'.running').exists()
    assert h9s['status']=='full_train_complete' and not (H9_OUT/'.running').exists()
    assert hs['source_sha256_before']==hs['source_sha256_after']==CFG['data']['expected_sha256']==h9s['source_sha256']
    assert hs['code_config_provenance']['runner_sha256']==sha256(H8_SCRIPT)
    assert hs['code_config_provenance']['config_sha256']==sha256(H8_CONFIG)
    assert h9s['h9_runner_sha256']==sha256(H9_SCRIPT) and h9s['h9_config_sha256']==sha256(H9_CONFIG)
    assert hs['folds']['scale_formula_id']==CFG['cache']['expected_scale_formula_id']
    source_stat=DATA.stat()
    if rehash_source:assert sha256(DATA)==hs['source_sha256_before']
    assert source_stat.st_size==hs['source_size_bytes']
    file_hashes={n:sha256(p) for n,p in cache_paths().items()}
    h9_hashes={'full_summary.json':sha256(H9_OUT/'full_summary.json'),'w1_exact_audit.json':sha256(H9_OUT/'w1_exact_audit.json')}
    arrays={}
    feat=H8_FULL/'full_features'
    expected={'batch_profiles':(10607,8,64),'window_profiles':(2121400,8,16),
      'batch_rv_by_scale':(6,10607,4),'window_rv_by_scale':(6,2121400,4),'batch_seq':(10607,),
      'window_seq':(2121400,),'batch_fold':(10607,),'window_fold':(2121400,),'window_index':(2121400,)}
    for name,shape in expected.items():
        arrays[name]=np.load(feat/f'{name}.npy',mmap_mode='r');assert arrays[name].shape==shape,(name,arrays[name].shape)
    scales=np.load(H8_FULL/'full_rms_scales_by_fold.npy');assert scales.shape==(5,8)
    arrays['scales_by_fold']=scales
    bseq=np.asarray(arrays['batch_seq']);wseq=np.asarray(arrays['window_seq'])
    bfold=np.asarray(arrays['batch_fold']);wfold=np.asarray(arrays['window_fold'])
    assert np.array_equal(wseq.reshape(-1,200),np.repeat(bseq[:,None],200,axis=1))
    assert np.array_equal(wfold.reshape(-1,200),np.repeat(bfold[:,None],200,axis=1))
    assert [int((bfold==f).sum()) for f in range(5)]==hs['folds']['sizes_sequences']
    assert h9s['h8_cache_source_sha256']==hs['source_sha256_before']
    stat={'size_bytes':source_stat.st_size,'mtime_ns':source_stat.st_mtime_ns}
    return hs,pilot,h9s,h9audit,arrays,scales,file_hashes,h9_hashes,stat


def prototype_fit(fold,unit,coin,arrays,scales_by_fold):
    p,rv,seq,objfold=H9.feature_arrays(arrays,unit,coin,fold)
    train_ids_all=np.flatnonzero(objfold!=fold);test_ids=np.flatnonzero(objfold==fold)
    fit_seed=H9.SEED+fold*100+H9.unit_index(unit)*100+7
    fit_ids=H9.choose_fit_ids(train_ids_all,seq,unit,fit_seed)
    scales=scales_by_fold[fold,:4] if coin=='i0' else scales_by_fold[fold,4:]
    result=H9.fit_scope(p,rv,scales,fit_ids,test_ids,np.empty(0,dtype=np.int64),fit_seed,modes=('w1',))
    # Independent direct call to H8 primitives verifies the prototype IDs selected by H9.
    D=H8.w1_distance_matrix(p[fit_ids],scales)
    starts=H9.CFG['fit']['kmedoids_restarts'];max_iter=H9.CFG['fit']['kmedoids_max_iterations']
    for k in KS:
        m_local,_,_=H8.kmedoids(D,k,fit_seed,starts=starts,max_iter=max_iter)
        assert np.array_equal(result[('w1',k)]['med_ids'],fit_ids[m_local]),f'prototype id replay mismatch {fold}/{unit}/{coin}/k{k}'
    return result,fit_ids,scales


def registry_rows(fold,unit,coin,results,seq,window_index):
    out=[]
    for k in KS:
        r=results[('w1',k)]
        for ci,mid in enumerate(r['med_ids']):
            out.append({'fold':fold,'unit':unit,'coin':coin,'k':k,'cluster_order':ci,
              'medoid_object_id':int(mid),'medoid_seq_ix':int(seq[mid]),
              'medoid_window_index':int(window_index[mid]) if unit=='window' else '',
              'profile_json':json.dumps(np.asarray(r['med_profiles'][ci]).tolist(),separators=(',',':'))})
    return out


def replay_fold0(hs,h9audit,arrays,scales_by_fold,pf):
    seq_batch=np.asarray(arrays['batch_seq']);fold_batch=np.asarray(arrays['batch_fold'])
    groups={int(s):i for i,s in enumerate(seq_batch)}
    old_plan=H9.raw_audit_plan(seq_batch,fold_batch,groups)
    registry=[];replayed=[]
    for unit in UNITS:
        seq=np.asarray(arrays[f'{unit}_seq']);fold=np.asarray(arrays[f'{unit}_fold'])
        window_index=arrays['window_index'] if unit=='window' else None
        for coin in COINS:
            result,fit_ids,scales=prototype_fit(0,unit,coin,arrays,scales_by_fold)
            registry.extend(registry_rows(0,unit,coin,result,seq,arrays['window_index']))
            replayed.extend(H9.exact_grid_audit(pf,coin,unit,scales,result,old_plan,seq,window_index,
                H9.CFG['cache']['window_grid'] if unit=='window' else H9.CFG['cache']['batch_grid'],groups))
    old={(r['coin'],r['unit'],r['k']):r for r in h9audit['records']}
    new={(r['coin'],r['unit'],r['k']):r for r in replayed}
    assert set(old)==set(new) and len(old)==12
    comparisons=[]
    for key in sorted(old):
        a=old[key];b=new[key]
        fields=('spearman_grid_vs_exact','nearest_medoid_agreement','grid_distance_mae','grid_distance_q95_abs_error')
        ok=(a['gate_passed']==b['gate_passed'] and a['n_objects']==b['n_objects'] and a['n_medoid_comparisons']==b['n_medoid_comparisons']
            and all(abs(float(a[f])-float(b[f]))<=1e-12 for f in fields))
        comparisons.append({'coin':key[0],'unit':key[1],'k':key[2],'matches_h9_audit':ok,
            'prior_rho':a['spearman_grid_vs_exact'],'replayed_rho':b['spearman_grid_vs_exact'],
            'prior_agreement':a['nearest_medoid_agreement'],'replayed_agreement':b['nearest_medoid_agreement']})
    return comparisons,registry,old_plan


def run_replay():
    if OUT.exists():raise FileExistsError(f'refusing to overwrite {OUT}')
    need=int(CFG['resources']['minimum_free_disk_gb']*1024**3);free=shutil.disk_usage(OUT.parent).free
    assert free>=need
    OUT.mkdir(parents=True);marker=OUT/'.running';marker.write_text('H10 replay gate running.\n')
    try:
        hs,pilot,h9s,h9audit,arrays,scales,cache_hashes,h9_hashes,stat=load_cache(rehash_source=True)
        pf=pq.ParquetFile(DATA);assert pf.num_row_groups==10607
        comparisons,registry,plan=replay_fold0(hs,h9audit,arrays,scales,pf)
        passed=all(x['matches_h9_audit'] for x in comparisons)
        write_csv(OUT/'fold0_prototype_registry.csv',registry)
        registry_sha=sha256(OUT/'fold0_prototype_registry.csv')
        h9_audit_seq=sorted(int(x['seq_ix']) for x in plan)
        pilot_hold=sorted(set(map(int,pilot['pilot']['heldout_seq_ix'])))
        dump_json(OUT/'prototype_replay.json',{'status':'pass' if passed else 'mismatch_stop',
            'h9_audit_sequence_ids':h9_audit_seq,'h8_pilot_heldout_sequence_ids':pilot_hold,
            'comparisons':comparisons,'all_12_match':passed,'fold0_registry_sha256':registry_sha,
            'prior_h9_audit_sha256':h9_hashes['w1_exact_audit.json'],'h8_cache_file_sha256':cache_hashes,
            'h9_summary_sha256':h9_hashes['full_summary.json'],'h8_runner_sha256':hs['code_config_provenance']['runner_sha256'],
            'h8_config_sha256':hs['code_config_provenance']['config_sha256'],'h9_runner_sha256':h9s['h9_runner_sha256'],
            'h9_config_sha256':h9s['h9_config_sha256'],'h10_runner_sha256':sha256(Path(__file__)),
            'h10_config_sha256':sha256(CONFIG_PATH),'source_sha256':hs['source_sha256_before'],'source_stat':stat,
            'prototype_replay_note':'H9 did not persist fold-0 W1 medoid IDs; H10 reproduced them with H9 fit/sample seeds, verified IDs by a direct H8 medoid re-fit, and required all saved H9 exact-audit metrics to reproduce within 1e-12.'})
        marker.unlink()
        if not passed:raise SystemExit('H10 stopped: fold-0 replay did not match prior H9 exact audit')
        dump_json(OUT/'preflight_summary.json',{'status':'prototype_replay_passed','source_sha256':hs['source_sha256_before'],
            'fold0_registry_sha256':registry_sha,'prior_h9_audit_sha256':h9_hashes['w1_exact_audit.json'],
            'available_free_bytes':free,'h8_cache_file_sha256':cache_hashes})
        print('H10 fold-0 prototype replay PASS: 12/12 H9 exact-audit cells reproduced.',flush=True)
    except SystemExit:
        raise
    except Exception:
        raise


def choose_fresh_sample(arrays,pilot,h9plan):
    seq=np.asarray(arrays['batch_seq']);fold=np.asarray(arrays['batch_fold']);
    excluded_h8=set(map(int,pilot['pilot']['heldout_seq_ix']))
    excluded_h9={int(x['seq_ix']) for x in h9plan}
    excluded=excluded_h8|excluded_h9
    rows=[]
    base_rng=np.random.default_rng(SEED)
    for f in range(5):
        candidates=np.unique(seq[fold==f]);candidates=np.asarray([int(x) for x in candidates if int(x) not in excluded],dtype=np.int64)
        assert len(candidates)>=CFG['sampling']['sequences_per_fold']
        rng=np.random.default_rng(SEED+f*1000+17)
        chosen=np.sort(rng.choice(candidates,CFG['sampling']['sequences_per_fold'],replace=False))
        win_rng=np.random.default_rng(SEED+f*1000+701)
        for sid in chosen:
            w=np.sort(win_rng.choice(200,CFG['sampling']['windows_per_sequence'],replace=False))
            rows.append({'fold':f,'seq_ix':int(sid),'row_group':int(np.flatnonzero(seq==sid)[0]),
                'windows':json.dumps(w.tolist(),separators=(',',':'))})
    assert len(rows)==200 and len({r['seq_ix'] for r in rows})==200
    assert all(sum(r['fold']==f for r in rows)==40 for f in range(5))
    assert not ({r['seq_ix'] for r in rows}&excluded)
    return rows,sorted(excluded_h8),sorted(excluded_h9)


def grid_distances(profiles,med_profiles,scales):
    profiles=np.asarray(profiles);med_profiles=np.asarray(med_profiles)
    assert profiles.ndim==3 and med_profiles.ndim==3, (profiles.shape,med_profiles.shape)
    assert profiles.shape[1:]==med_profiles.shape[1:], f'W1 profile shape mismatch: {profiles.shape} vs {med_profiles.shape}'
    assert profiles.shape[1]==len(scales), f'channel/scale mismatch: {profiles.shape} vs scales {np.shape(scales)}'
    q=H8.transform_w1(profiles,scales);m=H8.transform_w1(med_profiles,scales)
    return H8.cdist(q,m,metric='cityblock')/q.shape[1]


def audit_metrics(G,E,groups,tie_tol):
    rho=float(spearmanr(G.ravel(),E.ravel()).statistic)
    if not np.isfinite(rho):rho=None
    gl=G.argmin(axis=1);el=E.argmin(axis=1);regret=np.maximum(0,E[np.arange(len(E)),gl]-E.min(axis=1))
    abs_err=np.abs(G-E);relative=abs_err[E>0]/E[E>0]
    gm=np.partition(G,1,axis=1)[:,:2];em=np.partition(E,1,axis=1)[:,:2]
    gmargin=gm[:,1]-gm[:,0];emargin=em[:,1]-em[:,0]
    return {'rho':rho,'agreement':float(np.mean(gl==el)),
      'mae':float(abs_err.mean()),'p95_abs_error':float(np.quantile(abs_err,.95)),'max_abs_error':float(abs_err.max()),
      'relative_error_n':int(np.sum(E>0)),'mean_relative_error':float(relative.mean()) if len(relative) else None,
      'p95_relative_error':float(np.quantile(relative,.95)) if len(relative) else None,
      'max_relative_error':float(relative.max()) if len(relative) else None,
      'grid_tie_rate':float(np.mean(gmargin<=tie_tol)),'exact_tie_rate':float(np.mean(emargin<=tie_tol)),
      'mean_exact_assignment_regret':float(regret.mean()),'p95_exact_assignment_regret':float(np.quantile(regret,.95)),
      'max_exact_assignment_regret':float(regret.max()),'grid_margin_median':float(np.median(gmargin)),
      'grid_margin_q05':float(np.quantile(gmargin,.05)),'exact_margin_median':float(np.median(emargin)),
      'exact_margin_q05':float(np.quantile(emargin,.05))}


def exact_matrix(objects,med_raw,coin,scales):
    ch=CHANNELS[coin];out=np.empty((len(objects),len(med_raw)),dtype=np.float64)
    for i,obj in enumerate(objects):
        a=obj[:,ch]
        for j,med in enumerate(med_raw):out[i,j]=float(np.mean(H8.exact_w1(a,med[:,ch])/scales))
    return out


def medoid_raw(prototype,unit,coin,raw_cache,groups_by_seq):
    out=[]
    for sid,wi in zip(prototype['medoid_seq_ix'],prototype['medoid_window_index']):
        sid=int(sid)
        if sid not in raw_cache:
            _,raw=H8.read_object(H10_PF,groups_by_seq[sid]);raw_cache[sid]=raw
        x=raw_cache[sid]
        out.append(x if unit=='batch' else x[int(wi)*100:(int(wi)+1)*100])
    return out


def pooled_bootstrap(cases,seed):
    assert len(cases)==5 and {x['fold'] for x in cases}==set(range(5))
    B=int(CFG['bootstrap']['replicates']);rng=np.random.default_rng(seed)
    G=np.concatenate([x['G'] for x in cases]);E=np.concatenate([x['E'] for x in cases])
    seq=np.concatenate([x['seq_ids'] for x in cases])
    point=audit_metrics(G,E,seq,float(CFG['w1']['tie_tolerance']))
    sampled={key:[] for key in ('rho','agreement','mae','mean_exact_assignment_regret')}
    for _ in range(B):
        bg=[];be=[]
        for case in cases:
            unique=np.unique(case['seq_ids']);by_seq={sid:np.flatnonzero(case['seq_ids']==sid) for sid in unique}
            picks=rng.choice(unique,size=len(unique),replace=True)
            ids=np.concatenate([by_seq[sid] for sid in picks])
            bg.append(case['G'][ids]);be.append(case['E'][ids])
        m=audit_metrics(np.concatenate(bg),np.concatenate(be),None,float(CFG['w1']['tie_tolerance']))
        for key in sampled:
            value=m['mean_exact_assignment_regret'] if key=='mean_exact_assignment_regret' else m[key]
            if value is not None and np.isfinite(value):sampled[key].append(value)
    lo_q=(1-CFG['bootstrap']['confidence_level'])*50;hi_q=100-lo_q
    ci={key:[float(np.percentile(vals,lo_q)),float(np.percentile(vals,hi_q))] if vals else [None,None] for key,vals in sampled.items()}
    return point,ci


def raw_objects_for_fold(fold,sample_rows,arrays,pf,groups_by_seq):
    global H10_PF
    H10_PF=pf
    raw_cache={}
    for row in sample_rows:
        sid=int(row['seq_ix']);g=int(row['row_group'])
        got,x=H8.read_object(pf,g);assert got==sid
        raw_cache[sid]=x
    return raw_cache


def make_audit_case(kind,fold,coin,unit,k,objects,profiles,seq_ids,prototype,scales,raw_cache,groups_by_seq,object_win_indices=None):
    G=grid_distances(np.stack(profiles),prototype['profiles'],scales)
    medraw=medoid_raw(prototype,unit,coin,raw_cache,groups_by_seq)
    E=exact_matrix(objects,medraw,coin,scales)
    metric=audit_metrics(G,E,np.asarray(seq_ids),float(CFG['w1']['tie_tolerance']))
    n=len(objects)
    rho=metric['rho'];agree=metric['agreement']
    primary=(kind=='primary')
    metric_row={'sample_kind':kind,'fold':fold,'coin':coin,'unit':unit,'k':k,'n_objects':n,'n_medoid_comparisons':int(G.size),**metric,
      'rho_gate_pass':bool(rho is not None and rho>=CFG['w1']['rho_gate']) if primary else None,
      'agreement_gate_pass':bool(agree>=CFG['w1']['assignment_agreement_gate']) if primary else None,
      'cell_gate_pass':bool(rho is not None and rho>=CFG['w1']['rho_gate'] and agree>=CFG['w1']['assignment_agreement_gate']) if primary else None}
    case={'kind':kind,'fold':fold,'coin':coin,'unit':unit,'k':k,'rho':rho,'agreement':agree,'G':G,'E':E,'seq_ids':np.asarray(seq_ids,dtype=np.int64)}
    win_ids=[None]*n if object_win_indices is None else list(object_win_indices)
    assert len(win_ids)==n
    pairs=[]
    for oi in range(n):
        for mi in range(G.shape[1]):
            pairs.append({'sample_kind':kind,'fold':int(fold),'coin':coin,'unit':unit,'k':int(k),
              'object_order':oi,'seq_ix':int(seq_ids[oi]),'window_index':'' if win_ids[oi] is None else int(win_ids[oi]),
              'medoid_order':mi,'medoid_object_id':int(prototype['med_ids'][mi]),
              'medoid_seq_ix':int(prototype['medoid_seq_ix'][mi]),
              'medoid_window_index':'' if int(prototype['medoid_window_index'][mi])<0 else int(prototype['medoid_window_index'][mi]),
              'grid_distance':float(G[oi,mi]),'exact_distance':float(E[oi,mi])})
    return metric_row,case,pairs


def run_audit(arrays,prototypes,sample_rows,pf):
    seq_all=np.asarray(arrays['batch_seq']);groups_by_seq={int(sid):i for i,sid in enumerate(seq_all)}
    sample_by_fold={f:[r for r in sample_rows if r['fold']==f] for f in range(5)}
    metrics=[];cases=[];object_rows=[];pair_path=OUT/'distance_pairs.csv';pair_path.unlink(missing_ok=True)
    for f in range(5):
        fold_pairs=[]
        raw_cache=raw_objects_for_fold(f,sample_by_fold[f],arrays,pf,groups_by_seq)
        for coin in COINS:
            scales=arrays['scales_by_fold'][f,:4] if coin=='i0' else arrays['scales_by_fold'][f,4:]
            # Primary batch observations: one whole sequence per sampled source sequence.
            batch_profiles=arrays['batch_profiles'];batch_seq=np.asarray(arrays['batch_seq'])
            fold_rows=sample_by_fold[f]
            bobjects=[];bprofiles=[];bseq=[];bmeta=[]
            for r in fold_rows:
                sid=int(r['seq_ix']);gi=groups_by_seq[sid]
                bobjects.append(raw_cache[sid]);bprofiles.append(batch_profiles[gi,CHANNELS[coin],:]);bseq.append(sid)
                bmeta.append({'seq_ix':sid,'window_index':None,'selection':'primary_batch'})
            bgrid=H8.transform_w1(np.stack(bprofiles),scales);_ = bgrid
            for k in KS:
                proto=prototypes[(f,'batch',coin,k)]
                G=grid_distances(np.stack(bprofiles),proto['profiles'],scales)
                m=metric_from_grid(G)
                order=np.lexsort((np.asarray(bseq),m['margin']))
                bottom=max(1,int(round(len(bseq)*CFG['stress']['batch_fraction_lowest_grid_margin'])))
                chosen=order[:bottom]
                row,case,pairs=make_audit_case('primary',f,coin,'batch',k,bobjects,bprofiles,bseq,proto,scales,raw_cache,groups_by_seq)
                metrics.append(row);cases.append(case);fold_pairs.extend(pairs)
                object_rows.extend(dict(x,fold=f,coin=coin,unit='batch',k=k) for x in bmeta)
                so=[bobjects[i] for i in chosen];sp=[bprofiles[i] for i in chosen];ss=[bseq[i] for i in chosen]
                smeta=[{'seq_ix':int(bseq[i]),'window_index':None,'selection':'stress_batch_lowest20pct_grid_margin','grid_margin':float(m['margin'][i])} for i in chosen]
                row,case,pairs=make_audit_case('stress_batch_bottom20',f,coin,'batch',k,so,sp,ss,proto,scales,raw_cache,groups_by_seq)
                metrics.append(row);cases.append(case);fold_pairs.extend(pairs);object_rows.extend(dict(x,fold=f,coin=coin,unit='batch',k=k) for x in smeta)

                # Stress windows choose the smallest approximate nearest-vs-runner-up margin among all 200.
                wproto=prototypes[(f,'window',coin,k)]
                wprofiles=arrays['window_profiles'];wobjects=[];wp=[];wseq=[];wmeta=[]
                for r in fold_rows:
                    sid=int(r['seq_ix']);gi=groups_by_seq[sid];base=gi*200
                    allp=wprofiles[base:base+200,CHANNELS[coin],:]
                    gd=grid_distances(allp,wproto['profiles'],scales);wm=metric_from_grid(gd)
                    wi=int(np.argmin(wm['margin']))
                    wobjects.append(raw_cache[sid][wi*100:(wi+1)*100]);wp.append(allp[wi]);wseq.append(sid)
                    wmeta.append({'seq_ix':sid,'window_index':wi,'selection':'stress_window_minimum_grid_margin','grid_margin':float(wm['margin'][wi])})
                row,case,pairs=make_audit_case('stress_window_min_margin',f,coin,'window',k,wobjects,wp,wseq,wproto,scales,raw_cache,groups_by_seq,[x['window_index'] for x in wmeta])
                metrics.append(row);cases.append(case);fold_pairs.extend(pairs);object_rows.extend(dict(x,fold=f,coin=coin,unit='window',k=k) for x in wmeta)

            # Primary windows: four random nonoverlapping H8 window indices per fresh sequence.
            wobjects=[];wprofiles=[];wseq=[];wmeta=[];win_index=arrays['window_index']
            for r in fold_rows:
                sid=int(r['seq_ix']);gi=groups_by_seq[sid];x=raw_cache[sid]
                wins=json.loads(r['windows'])
                for wi in wins:
                    wobjects.append(x[wi*100:(wi+1)*100]);wprofiles.append(arrays['window_profiles'][gi*200+wi,CHANNELS[coin],:]);wseq.append(sid)
                    wmeta.append({'seq_ix':sid,'window_index':int(wi),'selection':'primary_random_window'})
            for k in KS:
                proto=prototypes[(f,'window',coin,k)]
                row,case,pairs=make_audit_case('primary',f,coin,'window',k,wobjects,wprofiles,wseq,proto,scales,raw_cache,groups_by_seq,[x['window_index'] for x in wmeta])
                metrics.append(row);cases.append(case);fold_pairs.extend(pairs);object_rows.extend(dict(x,fold=f,coin=coin,unit='window',k=k) for x in wmeta)
        pair_mode='w' if f==0 else 'a'
        with pair_path.open(pair_mode,newline='') as pfout:
            writer=csv.DictWriter(pfout,fieldnames=list(fold_pairs[0]))
            if f==0:writer.writeheader()
            writer.writerows(fold_pairs)
        print(f'audit fresh sample fold={f} complete; persisted {len(fold_pairs)} exact/grid pairs',flush=True)
    return metrics,cases,object_rows


def metric_from_grid(G):
    ordered=np.sort(G,axis=1)
    return {'margin':ordered[:,1]-ordered[:,0]}


def load_saved_cases(pair_path):
    grouped={}
    with Path(pair_path).open(newline='') as f:
        for r in csv.DictReader(f):
            key=(r['sample_kind'],int(r['fold']),r['coin'],r['unit'],int(r['k']))
            grouped.setdefault(key,[]).append(r)
    cases=[]
    for (kind,fold,coin,unit,k),rows in sorted(grouped.items()):
        rows.sort(key=lambda r:(int(r['object_order']),int(r['medoid_order'])))
        obj_orders=sorted({int(r['object_order']) for r in rows})
        med_orders=sorted({int(r['medoid_order']) for r in rows})
        assert obj_orders==list(range(len(obj_orders))) and med_orders==list(range(k))
        by_obj={i:[r for r in rows if int(r['object_order'])==i] for i in obj_orders}
        G=np.asarray([[float(r['grid_distance']) for r in by_obj[i]] for i in obj_orders])
        E=np.asarray([[float(r['exact_distance']) for r in by_obj[i]] for i in obj_orders])
        seq_ids=np.asarray([int(by_obj[i][0]['seq_ix']) for i in obj_orders],dtype=np.int64)
        m=audit_metrics(G,E,seq_ids,float(CFG['w1']['tie_tolerance']))
        cases.append({'kind':kind,'fold':fold,'coin':coin,'unit':unit,'k':k,'rho':m['rho'],'agreement':m['agreement'],'G':G,'E':E,'seq_ids':seq_ids})
    counts={kind:sum(c['kind']==kind for c in cases) for kind in ('primary','stress_batch_bottom20','stress_window_min_margin')}
    assert counts=={'primary':60,'stress_batch_bottom20':30,'stress_window_min_margin':30}, f'unexpected saved-distance case counts: {counts}'
    assert len(cases)==120
    assert sum(c['G'].size for c in cases)==22_320, 'unexpected object×medoid pair count'
    return cases


def aggregate(cases):
    pooled=[];gate_rows=[];interval_rows=[];counter=0
    groups={}
    for c in cases:groups.setdefault((c['kind'],c['coin'],c['unit'],c['k']),[]).append(c)
    for key,by_fold in sorted(groups.items()):
        kind,coin,unit,k=key
        assert len(by_fold)==5 and {x['fold'] for x in by_fold}==set(range(5))
        counter+=1;point,ci=pooled_bootstrap(by_fold,SEED+50000+counter)
        pooled.append({'sample_kind':kind,'coin':coin,'unit':unit,'k':k,'n_folds':5,
            'n_objects':sum(len(x['seq_ids']) for x in by_fold),'n_distance_pairs':sum(x['G'].size for x in by_fold),**point})
        interval_rows.append({'sample_kind':kind,'coin':coin,'unit':unit,'k':k,
            'bootstrap_replicates':CFG['bootstrap']['replicates'],'confidence_level':CFG['bootstrap']['confidence_level'],
            'rho_ci_low':ci['rho'][0],'rho_ci_high':ci['rho'][1],
            'agreement_ci_low':ci['agreement'][0],'agreement_ci_high':ci['agreement'][1],
            'mae_ci_low':ci['mae'][0],'mae_ci_high':ci['mae'][1],
            'mean_regret_ci_low':ci['mean_exact_assignment_regret'][0],
            'mean_regret_ci_high':ci['mean_exact_assignment_regret'][1],
            'interpretation':'descriptive CI conditional on the frozen fold-specific medoids; no CI gate'})
    primary=[x for x in cases if x['kind']=='primary']
    scope_rows=[]
    for case in sorted(primary,key=lambda x:(x['coin'],x['unit'],x['k'],x['fold'])):
        rp=bool(case['rho'] is not None and case['rho']>=CFG['w1']['rho_gate'])
        ap=bool(case['agreement']>=CFG['w1']['assignment_agreement_gate'])
        gate_rows.append({'coin':case['coin'],'unit':case['unit'],'k':case['k'],'fold':case['fold'],
            'rho':case['rho'],'agreement':case['agreement'],'rho_pass':rp,'agreement_pass':ap,
            'cell_pass':rp and ap,'rho_gate':CFG['w1']['rho_gate'],
            'agreement_gate':CFG['w1']['assignment_agreement_gate']})
    assert len(gate_rows)==60
    for coin in COINS:
        for unit in UNITS:
            for k in KS:
                rows=[x for x in gate_rows if x['coin']==coin and x['unit']==unit and x['k']==k]
                assert len(rows)==5
                scope_rows.append({'coin':coin,'unit':unit,'k':k,'folds':5,
                    'rho_folds_passed':sum(bool(r['rho_pass']) for r in rows),
                    'agreement_folds_passed':sum(bool(r['agreement_pass']) for r in rows),
                    'all_five_rho_pass':all(r['rho_pass'] for r in rows),
                    'all_five_agreement_pass':all(r['agreement_pass'] for r in rows),
                    'all_five_both_pass':all(r['cell_pass'] for r in rows)})
    return pooled,interval_rows,gate_rows,scope_rows


def plot_outputs(metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir=OUT/'figures';figdir.mkdir(parents=True,exist_ok=True)
    primary=[r for r in metrics if r['sample_kind']=='primary']
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True,sharey=True)
    for ax,(coin,unit) in zip(axes.flat,[(c,u) for c in COINS for u in UNITS]):
        rows=sorted([r for r in primary if r['coin']==coin and r['unit']==unit],key=lambda r:(r['k'],r['fold']))
        labels=[f"k{r['k']} f{r['fold']}" for r in rows]
        vals=[r['agreement'] for r in rows]
        colors=['#2a9d8f' if r['cell_gate_pass'] else '#e76f51' for r in rows]
        ax.bar(np.arange(len(rows)),vals,color=colors);ax.axhline(CFG['w1']['assignment_agreement_gate'],color='black',ls='--',lw=1)
        ax.set_title(f'{coin} {unit}');ax.set_xticks(np.arange(len(rows)));ax.set_xticklabels(labels,rotation=90,fontsize=7);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Primary sample: exact/grid nearest-medoid agreement (red = any gate miss)');fig.tight_layout();fig.savefig(figdir/'primary_gate_agreement.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5))
    for kind,mark in [('primary','o'),('stress_window_min_margin','x'),('stress_batch_bottom20','s')]:
        rows=[r for r in metrics if r['sample_kind']==kind]
        ax.scatter([r['grid_margin_median'] for r in rows],[r['exact_margin_median'] for r in rows],label=kind,marker=mark,alpha=.7)
    ax.set_xlabel('Median approximate-grid margin');ax.set_ylabel('Median exact-W1 margin');ax.grid(alpha=.25);ax.legend(frameon=False,fontsize=8)
    ax.set_title('Margins: nearest vs second-nearest frozen medoid');fig.tight_layout();fig.savefig(figdir/'grid_vs_exact_margins.png',dpi=140);plt.close(fig)


def full_run():
    replay_path=OUT/'prototype_replay.json'
    assert replay_path.exists(),'run --stage replay first'
    replay=json.loads(replay_path.read_text());assert replay['status']=='pass','prototype replay did not pass'
    assert sha256(Path(__file__))==replay['h10_runner_sha256'] and sha256(CONFIG_PATH)==replay['h10_config_sha256']
    if (OUT/'.running').exists():raise RuntimeError('H10 output has incomplete marker')
    if (OUT/'full_summary.json').exists():raise FileExistsError('H10 full result already exists')
    hs,pilot,h9s,h9audit,arrays,scales,cache_hashes,h9_hashes,stat=load_cache(rehash_source=False)
    assert cache_hashes==replay['h8_cache_file_sha256'] and h9_hashes=={'full_summary.json':replay['h9_summary_sha256'],'w1_exact_audit.json':replay['prior_h9_audit_sha256']}
    assert stat==replay['source_stat'],'source file metadata changed after replay'
    free=shutil.disk_usage(OUT.parent).free;need=int(CFG['resources']['minimum_free_disk_gb']*1024**3);assert free>=need
    marker=OUT/'.running';marker.write_text('H10 fresh audit running.\n');t0=time.time()
    seq=np.asarray(arrays['batch_seq']);fold=np.asarray(arrays['batch_fold']);groups={int(s):i for i,s in enumerate(seq)}
    h9_plan=H9.raw_audit_plan(seq,fold,groups)
    sample_source=ROOT/CFG['sampling']['reuse_sample_csv']
    assert sha256(sample_source)==CFG['sampling']['reuse_sample_sha256'], 'preserved H10 sample hash mismatch'
    with sample_source.open(newline='') as f:
        saved_rows=list(csv.DictReader(f))
    sample_rows=[{'fold':int(r['fold']),'seq_ix':int(r['seq_ix']),'row_group':int(r['row_group']),'windows':r['windows']} for r in saved_rows]
    assert len(sample_rows)==200 and len({r['seq_ix'] for r in sample_rows})==200
    assert all(sum(r['fold']==f for r in sample_rows)==40 for f in range(5))
    expected_h8=set(map(int,pilot['pilot']['heldout_seq_ix']));expected_h9={int(x['seq_ix']) for x in h9_plan}
    assert not ({r['seq_ix'] for r in sample_rows}&(expected_h8|expected_h9)), 'preserved sample intersects excluded sequences'
    assert all(len(json.loads(r['windows']))==4 and len(set(json.loads(r['windows'])))==4 for r in sample_rows)
    sample_path=OUT/'fresh_sample.csv';shutil.copyfile(sample_source,sample_path);sample_sha=sha256(sample_path)
    assert sample_sha==CFG['sampling']['reuse_sample_sha256']
    exclude_h8=sorted(expected_h8);exclude_h9=sorted(expected_h9)
    # Rebuild all folds with H9's fixed seeds and assert fold-0 IDs match the replay registry.
    prototypes={};registry=[]
    for f in range(5):
        for unit in UNITS:
            for coin in COINS:
                result,fit_ids,scales_coin=prototype_fit(f,unit,coin,arrays,scales)
                _,_,objseq,_=H9.feature_arrays(arrays,unit,coin,f)
                win_index=np.asarray(arrays['window_index']) if unit=='window' else None
                for k in KS:
                    r=result[('w1',k)];med_ids=np.asarray(r['med_ids'])
                    prototypes[(f,unit,coin,k)]={'med_ids':med_ids,'medoid_seq_ix':objseq[med_ids].astype(np.int64),
                        'medoid_window_index':win_index[med_ids].astype(np.int64) if unit=='window' else np.full(k,-1,dtype=np.int64),
                        'profiles':np.asarray(r['med_profiles']),'scales':np.asarray(scales_coin)}
                registry.extend(registry_rows(f,unit,coin,result,objseq,arrays['window_index']))
    fold0_rows=[r for r in registry if r['fold']==0]
    # Compare deterministic fold-0 prototype identities with the replay registry.
    with (OUT/'fold0_prototype_registry.csv').open(newline='') as f:
        replay_reg=list(csv.DictReader(f))
    identity=('fold','unit','coin','k','cluster_order','medoid_object_id','medoid_seq_ix','medoid_window_index')
    fold0_reg=[r for r in registry if r['fold']==0]
    def identity_rows(rows):
        return [tuple(str(r[x]) for x in identity) for r in rows]
    assert identity_rows(fold0_reg)==[tuple(r[x] for x in identity) for r in replay_reg], 'fold-0 prototype registry differs from replay'
    write_csv(OUT/'prototype_registry.csv',registry);prototype_sha=sha256(OUT/'prototype_registry.csv')
    metrics,cases,object_rows=run_audit(arrays,prototypes,sample_rows,pq.ParquetFile(DATA))
    write_csv(OUT/'audit_objects.csv',object_rows)
    write_csv(OUT/'cell_metrics.csv',metrics)
    pair_sha=sha256(OUT/'distance_pairs.csv')
    saved_cases=load_saved_cases(OUT/'distance_pairs.csv')
    pooled,intervals,gates,scope_summary=aggregate(saved_cases)
    write_csv(OUT/'pooled_descriptive.csv',pooled);write_csv(OUT/'bootstrap_intervals.csv',intervals);write_csv(OUT/'scope_gates.csv',gates);write_csv(OUT/'scope_summary.csv',scope_summary)
    plot_outputs(metrics)
    after=DATA.stat();assert after.st_size==stat['size_bytes'] and after.st_mtime_ns==stat['mtime_ns']
    assert len(sample_rows)==200 and len({r['seq_ix'] for r in sample_rows})==200
    sample_audit_hash=sha256(OUT/'audit_objects.csv')
    summary={'status':'h10_complete','source':str(DATA),'source_sha256':hs['source_sha256_before'],'source_stat':stat,
      'h8_cache_status':hs['status'],'h9_status':h9s['status'],'h8_source_sha256':hs['source_sha256_before'],
      'h8_runner_sha256':hs['code_config_provenance']['runner_sha256'],'h8_config_sha256':hs['code_config_provenance']['config_sha256'],
      'h9_runner_sha256':h9s['h9_runner_sha256'],'h9_config_sha256':h9s['h9_config_sha256'],
      'h10_runner_sha256':sha256(Path(__file__)),'h10_config_sha256':sha256(CONFIG_PATH),
      'h8_cache_file_sha256':cache_hashes,'h9_audit_file_sha256':h9_hashes,
      'prototype_replay_sha256':sha256(replay_path),'prototype_registry_sha256':prototype_sha,
      'fresh_sample_sha256':sample_sha,'audit_objects_sha256':sample_audit_hash,'distance_pairs_sha256':pair_sha,
      'sampling':{'seed':SEED,'n_unique_sequences':len(sample_rows),'sequences_per_fold':[sum(x['fold']==f for x in sample_rows) for f in range(5)],
        'random_windows_per_sequence':CFG['sampling']['windows_per_sequence'],'primary_random_windows':len(sample_rows)*CFG['sampling']['windows_per_sequence'],
        'excluded_h8_pilot_heldout_n':len(exclude_h8),'excluded_h9_exact_audit_n':len(exclude_h9),
        'excluded_union_n':len(set(exclude_h8)|set(exclude_h9)),'sample_rows':sample_rows},
      'prototype_registry_rows':len(registry),'prototype_registry_replay_fold0_matches':True,
      'distance_pair_rows':sum(1 for _ in (OUT/'distance_pairs.csv').open())-1,
      'fixed_grid':{'batch':CFG['w1']['batch_grid'],'window':CFG['w1']['window_grid'],'rho_gate':CFG['w1']['rho_gate'],
        'agreement_gate':CFG['w1']['assignment_agreement_gate'],'k_values':KS},
      'exact_audit_metrics':metrics,'scope_gates':gates,'scope_summary':scope_summary,'pooled_descriptive':pooled,'bootstrap_intervals':intervals,
      'bootstrap_note':'whole sequences resampled with replacement within each fold; intervals condition on the frozen fold-specific medoids; no CI gate',
      'stress_definitions':{'window':'for each sampled sequence, coin, and k, one minimum approximate grid margin among all 200 windows',
        'batch':'bottom 20% approximate grid margins among 40 primary batches within each fold, coin, and k',
        'tie_break':'np.argmin selects first frozen medoid in H9 medoid order; margin ties in window selection use lowest window index; batch stress ties use ascending seq_ix'},
      'metric_definitions':{'margin':'second-nearest minus nearest medoid distance','tie_tolerance':CFG['w1']['tie_tolerance'],
        'relative_error':'computed only for exact distances > 0','assignment_regret':'exact distance to grid-chosen medoid minus minimum exact distance',
        'scope_gate':'every one of five fold cells passes rho and agreement thresholds separately'},
      'runtime_seconds':float(time.time()-t0),'disk_free_before_audit_bytes':free,
      'h8_cache_note':'H8 and H9 files were opened/read only; neither was modified.'}
    dump_json(OUT/'full_summary.json',summary)
    marker.unlink()
    print(f'H10 complete: 200 fresh sequences, 800 primary windows; output {OUT}',flush=True)



def aggregate_saved_only():
    replay_path=OUT/'prototype_replay.json'
    assert replay_path.exists(),'missing fold-0 replay record'
    replay=json.loads(replay_path.read_text());assert replay['status']=='pass' and replay['all_12_match']
    assert sha256(CONFIG_PATH)==replay['h10_config_sha256'],'H10 configuration changed after prototype replay'
    assert not (OUT/'full_summary.json').exists(),'refusing to overwrite existing H10 summary'
    hs,pilot,h9s,h9audit,arrays,scales,cache_hashes,h9_hashes,stat=load_cache(rehash_source=False)
    assert cache_hashes==replay['h8_cache_file_sha256']
    assert h9_hashes=={'full_summary.json':replay['h9_summary_sha256'],'w1_exact_audit.json':replay['prior_h9_audit_sha256']}
    pair_path=OUT/'distance_pairs.csv';assert pair_path.exists()
    pair_sha=sha256(pair_path);cases=load_saved_cases(pair_path)
    metrics=[]
    for c in cases:
        m=audit_metrics(c['G'],c['E'],c['seq_ids'],float(CFG['w1']['tie_tolerance']))
        primary=c['kind']=='primary';rho=m['rho'];agree=m['agreement']
        metrics.append({'sample_kind':c['kind'],'fold':c['fold'],'coin':c['coin'],'unit':c['unit'],'k':c['k'],
          'n_objects':int(len(c['seq_ids'])),'n_medoid_comparisons':int(c['G'].size),**m,
          'rho_gate_pass':bool(rho is not None and rho>=CFG['w1']['rho_gate']) if primary else None,
          'agreement_gate_pass':bool(agree>=CFG['w1']['assignment_agreement_gate']) if primary else None,
          'cell_gate_pass':bool(rho is not None and rho>=CFG['w1']['rho_gate'] and agree>=CFG['w1']['assignment_agreement_gate']) if primary else None})
    write_csv(OUT/'cell_metrics_rebuilt_from_pairs.csv',metrics)
    pooled,intervals,gates,scope_summary=aggregate(cases)
    write_csv(OUT/'pooled_descriptive.csv',pooled);write_csv(OUT/'bootstrap_intervals.csv',intervals)
    write_csv(OUT/'scope_gates.csv',gates);write_csv(OUT/'scope_summary.csv',scope_summary)
    plot_outputs(metrics)
    sample_path=OUT/'fresh_sample.csv';sample_sha=sha256(sample_path)
    assert sample_sha==CFG['sampling']['reuse_sample_sha256']
    with sample_path.open(newline='') as f:sample=[{'fold':int(r['fold']),'seq_ix':int(r['seq_ix']),'row_group':int(r['row_group']),'windows':r['windows']} for r in csv.DictReader(f)]
    seq=np.asarray(arrays['batch_seq']);fold=np.asarray(arrays['batch_fold']);groups={int(s):i for i,s in enumerate(seq)}
    h9plan=H9.raw_audit_plan(seq,fold,groups)
    excluded_h8=set(map(int,pilot['pilot']['heldout_seq_ix']));excluded_h9={int(x['seq_ix']) for x in h9plan}
    assert len(sample)==200 and len({r['seq_ix'] for r in sample})==200
    assert not ({r['seq_ix'] for r in sample}&(excluded_h8|excluded_h9))
    summary={'status':'h10_complete','finalized_from_saved_distances_only':True,
      'source':str(DATA),'source_sha256':hs['source_sha256_before'],'source_stat':stat,
      'h8_cache_status':hs['status'],'h9_status':h9s['status'],'h8_source_sha256':hs['source_sha256_before'],
      'h8_runner_sha256':hs['code_config_provenance']['runner_sha256'],'h8_config_sha256':hs['code_config_provenance']['config_sha256'],
      'h9_runner_sha256':h9s['h9_runner_sha256'],'h9_config_sha256':h9s['h9_config_sha256'],
      'h10_runner_sha256':sha256(Path(__file__)),'h10_config_sha256':sha256(CONFIG_PATH),
      'prototype_replay_runner_sha256':replay['h10_runner_sha256'],'prototype_replay_config_sha256':replay['h10_config_sha256'],
      'h8_cache_file_sha256':cache_hashes,'h9_audit_file_sha256':h9_hashes,
      'prototype_replay_sha256':sha256(replay_path),'prototype_registry_sha256':sha256(OUT/'prototype_registry.csv'),
      'fresh_sample_sha256':sample_sha,'audit_objects_sha256':sha256(OUT/'audit_objects.csv'),
      'cell_metrics_sha256':sha256(OUT/'cell_metrics.csv'),'distance_pairs_sha256':pair_sha,
      'distance_pair_rows':sum(1 for _ in pair_path.open())-1,
      'sampling':{'source_sample_csv':CFG['sampling']['reuse_sample_csv'],'seed':SEED,'n_unique_sequences':len(sample),
        'sequences_per_fold':[sum(r['fold']==f for r in sample) for f in range(5)],
        'primary_random_windows':sum(len(json.loads(r['windows'])) for r in sample),
        'excluded_h8_pilot_heldout_n':len(excluded_h8),'excluded_h9_exact_audit_n':len(excluded_h9),
        'excluded_union_n':len(excluded_h8|excluded_h9)},
      'case_counts':{'primary':60,'stress_batch_bottom20':30,'stress_window_min_margin':30,'total':len(cases)},
      'prototype_registry_sha256':sha256(OUT/'prototype_registry.csv'),
      'exact_audit_metrics':metrics,'scope_gates':gates,'scope_summary':scope_summary,
      'pooled_descriptive':pooled,'bootstrap_intervals':intervals,
      'bootstrap_note':'resampled whole sequences with replacement within each fold from persisted object×medoid distance pairs; intervals condition on frozen fold-specific medoids; no CI gate',
      'distance_pair_fields':['sample_kind','fold','coin','unit','k','object_order','seq_ix','window_index','medoid_order','medoid_object_id','medoid_seq_ix','medoid_window_index','grid_distance','exact_distance'],
      'metric_definitions':{'margin':'second-nearest minus nearest medoid distance','tie_tolerance':CFG['w1']['tie_tolerance'],
        'relative_error':'computed only for exact distances > 0','assignment_regret':'exact distance to grid-chosen medoid minus minimum exact distance',
        'scope_gate':'every one of five fold cells passes rho and agreement thresholds separately'},
      'finalization_note':'All exact/grid distances came from the saved distance_pairs.csv; no raw parquet rows were reread during this aggregate-only finalization. H8/H9 caches were read only.'}
    dump_json(OUT/'full_summary.json',summary)
    print(f'H10 aggregation complete from saved pairs: {len(cases)} cells, {summary["distance_pair_rows"]} pairs.',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['replay','full','aggregate'],required=True)
    args=ap.parse_args()
    if args.stage=='replay':run_replay()
    elif args.stage=='full':full_run()
    else:aggregate_saved_only()


if __name__=='__main__':main()
