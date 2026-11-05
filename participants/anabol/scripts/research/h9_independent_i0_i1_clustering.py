"""H9: independently cluster i0 and i1 dv distributions and H7 R/V summaries."""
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
from sklearn.metrics import adjusted_rand_score, silhouette_score

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / 'notebooks/configs/h9_independent_i0_i1_clustering.yaml'
CFG = yaml.safe_load(CONFIG_PATH.read_text())
H8_SCRIPT = ROOT / CFG['cache']['h8_runner']
H8_CONFIG = ROOT / CFG['cache']['h8_config']
H8_OUT = ROOT / CFG['cache']['h8_output']
H8_FULL = H8_OUT / 'full_train'
DATA = ROOT / CFG['data']['path']
OUT = ROOT / CFG['output']['directory']
SEED = int(CFG['experiment']['seed'])
K_VALUES = tuple(CFG['experiment']['k_values'])
COINS = ('i0', 'i1')
MODES = ('w1', 'rv')
UNITS = ('batch', 'window')
CHANNELS = {'i0': slice(0, 4), 'i1': slice(4, 8)}
RVS = {'i0': slice(0, 2), 'i1': slice(2, 4)}


def load_h8():
    spec = importlib.util.spec_from_file_location('h8_readonly_helpers', H8_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load H8 helpers from {H8_SCRIPT}')
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.dont_write_bytecode = True
    spec.loader.exec_module(module)
    return module


H8 = load_h8()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump_json(path: Path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n')


def write_csv(path: Path, rows):
    if not rows:
        path.write_text('')
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def validate_cache():
    summary_path = H8_FULL / 'full_summary.json'
    assert summary_path.exists(), f'missing H8 cache summary: {summary_path}'
    summary = json.loads(summary_path.read_text())
    pilot = json.loads((H8_OUT / 'pilot_summary.json').read_text())
    assert summary['status'] == 'full_train_complete'
    assert not (H8_FULL / '.running').exists(), 'H8 cache has incomplete marker'
    source_sha = CFG['data']['expected_sha256']
    assert summary['source_sha256_before'] == source_sha == summary['source_sha256_after']
    assert summary['source_size_bytes'] == DATA.stat().st_size
    current_source_sha = file_sha256(DATA)
    assert current_source_sha == source_sha, f'H9 source hash mismatch: {current_source_sha}'
    h8_runner_sha = file_sha256(H8_SCRIPT)
    h8_config_sha = file_sha256(H8_CONFIG)
    assert h8_runner_sha == summary['code_config_provenance']['runner_sha256']
    assert h8_config_sha == summary['code_config_provenance']['config_sha256']
    assert pilot['design_signature'] == summary['code_config_provenance']['design_signature']
    assert summary['code_config_provenance']['pilot_gate_passed'] is True
    assert summary['folds']['scale_formula_id'] == CFG['cache']['scale_formula_id']

    feat = H8_FULL / 'full_features'
    expected_shapes = {
        'batch_profiles.npy': (10607, 8, CFG['cache']['batch_grid']),
        'window_profiles.npy': (2121400, 8, CFG['cache']['window_grid']),
        'batch_rv_by_scale.npy': (6, 10607, 4),
        'window_rv_by_scale.npy': (6, 2121400, 4),
        'batch_active_by_scale.npy': (6, 10607, 2),
        'window_active_by_scale.npy': (6, 2121400, 2),
        'batch_seq.npy': (10607,), 'window_seq.npy': (2121400,),
        'batch_fold.npy': (10607,), 'window_fold.npy': (2121400,),
        'window_index.npy': (2121400,),
    }
    arrays = {}
    for name, shape in expected_shapes.items():
        arr = np.load(feat / name, mmap_mode='r')
        assert arr.shape == shape, f'{name} shape={arr.shape}; expected {shape}'
        arrays[name[:-4]] = arr
    bseq = arrays['batch_seq']; wseq = arrays['window_seq']
    bfold = arrays['batch_fold']; wfold = arrays['window_fold']
    assert np.array_equal(wseq.reshape(10607, 200), np.repeat(bseq[:, None], 200, axis=1))
    assert np.array_equal(wfold.reshape(10607, 200), np.repeat(bfold[:, None], 200, axis=1))
    sizes = [int((bfold == f).sum()) for f in range(5)]
    assert sizes == summary['folds']['sizes_sequences']
    scales_by_fold = np.load(H8_FULL / 'full_rms_scales_by_fold.npy')
    assert scales_by_fold.shape == (5, 8)
    full_scales = np.asarray(summary['folds']['full_fit_scales']['tiled'], dtype=np.float64)
    assert full_scales.shape == (8,) and np.isfinite(full_scales).all() and np.all(full_scales > 0)
    assert np.array_equal(full_scales[:4], full_scales[4:])
    assert np.allclose(scales_by_fold[:, :4], scales_by_fold[:, 4:])
    return summary, pilot, arrays, scales_by_fold, full_scales, h8_runner_sha, h8_config_sha


def feature_arrays(arrays, unit, coin, scale_index):
    if unit == 'batch':
        profiles = arrays['batch_profiles'][:, CHANNELS[coin], :]
        rv = arrays['batch_rv_by_scale'][scale_index, :, RVS[coin]]
        seq = arrays['batch_seq']
        fold = arrays['batch_fold']
    else:
        profiles = arrays['window_profiles'][:, CHANNELS[coin], :]
        rv = arrays['window_rv_by_scale'][scale_index, :, RVS[coin]]
        seq = arrays['window_seq']
        fold = arrays['window_fold']
    assert profiles.shape[1] == 4 and rv.shape[1] == 2
    return profiles, rv, seq, fold


def choose_fit_ids(train_ids, seq, unit, seed):
    rng = np.random.default_rng(seed)
    if unit == 'window':
        offsets = H8.sample_windows(
            seq[train_ids], rng,
            per_seq=CFG['fit']['windows_per_train_sequence'],
            max_seq=CFG['fit']['window_train_sequences'],
        )
        return train_ids[offsets]
    maximum = int(CFG['fit']['batch_train_max'])
    if len(train_ids) > maximum:
        return np.sort(rng.choice(train_ids, maximum, replace=False))
    return train_ids.copy()


def silhouette_ids(test_ids, seq, seed):
    if len(test_ids) > CFG['validation']['silhouette_object_threshold']:
        offsets = H8.sample_windows(
            seq[test_ids], np.random.default_rng(seed),
            per_seq=CFG['validation']['silhouette_objects_per_sequence'],
            max_seq=CFG['validation']['silhouette_sequences'],
        )
        return np.sort(test_ids[offsets])
    return test_ids.copy()


def fit_scope(profiles, rv, scales, train_ids, test_ids, sil_ids, seed, modes=MODES):
    assert len(train_ids) > max(K_VALUES) and len(test_ids) > 0
    out = {}
    for mode in modes:
        if mode == 'w1':
            train_values = profiles[train_ids]
            train_d = H8.w1_distance_matrix(train_values, scales)
            sil_d = H8.w1_distance_matrix(profiles[sil_ids], scales) if len(sil_ids) > 4 else None
            transform = {'rms_increment_scales': np.asarray(scales).tolist()}
        else:
            train_values = rv[train_ids]
            mean = train_values.mean(axis=0)
            std = train_values.std(axis=0, ddof=0)
            assert np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std > 0), f'invalid train R/V std {std}'
            train_d = H8.rv_distance_matrix(train_values, mean, std)
            sil_d = H8.rv_distance_matrix(rv[sil_ids], mean, std) if len(sil_ids) > 4 else None
            transform = {'mean': mean.tolist(), 'std': std.tolist()}
        for k in K_VALUES:
            med_local, _, train_loss = H8.kmedoids(
                train_d, k, seed,
                starts=CFG['fit']['kmedoids_restarts'],
                max_iter=CFG['fit']['kmedoids_max_iterations'],
            )
            med_ids = train_ids[med_local]
            if mode == 'w1':
                pred, dist = H8.assign_w1_indices(profiles, test_ids, profiles[med_ids], scales)
                med_profiles = profiles[med_ids]
            else:
                pred, dist = H8.assign_rv(rv[test_ids], rv[med_ids], mean, std)
                med_profiles = rv[med_ids]
            sil = None
            if k > 1 and sil_d is not None:
                pos = np.searchsorted(test_ids, sil_ids)
                sil_labels = pred[pos]
                if len(np.unique(sil_labels)) > 1:
                    sil = float(silhouette_score(sil_d, sil_labels, metric='precomputed'))
            out[(mode, k)] = {
                'train_ids': train_ids, 'med_ids': med_ids, 'pred': pred,
                'dist': dist, 'silhouette': sil, 'train_loss': float(train_loss),
                'transform': transform, 'med_profiles': med_profiles,
                'test_ids': test_ids, 'sil_ids': sil_ids,
            }
        del train_d, sil_d, train_values
    return out


def make_metrics(rows, fold, unit, coin, seq, train_seq, test_seq, results):
    for mode in MODES:
        for k in K_VALUES:
            if (mode, k) not in results:
                continue
            r = results[(mode, k)]
            cluster_counts = []
            heldout_seq = seq[r['test_ids']]
            for cl in range(k):
                mask = r['pred'] == cl
                cluster_counts.append({
                    'cluster': cl, 'n_objects': int(mask.sum()),
                    'n_sequences': int(np.unique(heldout_seq[mask]).size),
                })
            rows.append({
                'fold': fold, 'unit': unit, 'coin': coin, 'method': mode, 'k': k,
                'train_sequences': int(len(train_seq)), 'heldout_sequences': int(len(test_seq)),
                'train_objects_for_medoids': int(len(r['train_ids'])),
                'heldout_objects': int(len(r['pred'])),
                'heldout_mean_distance': float(np.mean(r['dist'])),
                'heldout_median_distance': float(np.median(r['dist'])),
                'heldout_silhouette_sample': r['silhouette'],
                'clusters': json.dumps(cluster_counts, separators=(',', ':')),
                'medoid_seq_ix': json.dumps(np.asarray(seq)[r['med_ids']].astype(int).tolist()),
                'scaler': json.dumps(r['transform'], separators=(',', ':')),
            })


def raw_audit_plan(seq, fold, groups_by_seq):
    heldout_seq = np.unique(seq[fold == 0])
    rng = np.random.default_rng(SEED + CFG['audit']['seed_offset'])
    selected = np.sort(rng.choice(heldout_seq, min(CFG['audit']['sequences'], len(heldout_seq)), replace=False))
    windows = {}
    for sid in selected:
        windows[int(sid)] = np.sort(rng.choice(CFG['data']['windows_per_sequence'], CFG['audit']['windows_per_sequence'], replace=False)).tolist()
    return [{'seq_ix': int(sid), 'row_group': int(groups_by_seq[int(sid)]), 'windows': windows[int(sid)]} for sid in selected]


def exact_grid_audit(pf, coin, unit, scales, result, audit_plan, seq, window_index, grid, groups_by_seq):
    mode_result={k:result[('w1',k)] for k in (2,3,4)}
    all_med_ids=np.concatenate([mode_result[k]['med_ids'] for k in (2,3,4)])
    raw_by_seq={}
    wanted=set(int(r['seq_ix']) for r in audit_plan)|set(int(seq[mid]) for mid in all_med_ids)
    for sid in sorted(wanted):
        sid_check,x=H8.read_object(pf,groups_by_seq[sid]); assert sid_check==sid
        raw_by_seq[sid]=x[:,CHANNELS[coin]]
    if unit=='batch':
        obs=[]; obs_ids=[]
        for r in audit_plan:
            sid=r['seq_ix'];obs.append(raw_by_seq[sid]);obs_ids.append((sid,None))
    else:
        obs=[];obs_ids=[]
        for r in audit_plan:
            sid=r['seq_ix']
            for wi in r['windows']:
                obs.append(raw_by_seq[sid][wi*100:(wi+1)*100]);obs_ids.append((sid,wi))
    audit_profiles=np.stack([H8.quantile_profile(x,grid) for x in obs])
    records=[]
    for k,r in mode_result.items():
        med_raw=[]
        for mid in r['med_ids']:
            sid=int(seq[mid]);x=raw_by_seq[sid]
            if unit=='batch':med_raw.append(x)
            else:
                wi=int(window_index[mid]);med_raw.append(x[wi*100:(wi+1)*100])
        med_raw=np.asarray(med_raw)
        med_grid=r['med_profiles']
        grid_dist=np.mean(np.abs(audit_profiles[:,None,:,:]-med_grid[None,:,:,:]) / scales[None,None,:,None],axis=(2,3))
        exact_dist=np.empty_like(grid_dist)
        for oi,obj in enumerate(obs):
            for mi,med in enumerate(med_raw):
                exact_dist[oi,mi]=np.mean(H8.exact_w1(obj,med)/scales)
        rho=float(spearmanr(grid_dist.ravel(),exact_dist.ravel()).statistic)
        if not np.isfinite(rho):rho=0.0
        agree=float(np.mean(grid_dist.argmin(axis=1)==exact_dist.argmin(axis=1)))
        records.append({'coin':coin,'unit':unit,'k':k,'n_objects':len(obs),'n_medoid_comparisons':int(exact_dist.size),
            'spearman_grid_vs_exact':rho,'nearest_medoid_agreement':agree,
            'grid_distance_mae':float(np.mean(np.abs(grid_dist-exact_dist))),
            'grid_distance_q95_abs_error':float(np.quantile(np.abs(grid_dist-exact_dist),.95)),
            'gate_passed':bool(rho>=CFG['audit']['rank_correlation_min'] and agree>=CFG['audit']['assignment_agreement_min'])})
    return records


def cv_cross_coin(rows, f, unit, k, mode, by_coin):
    r0=by_coin['i0'][(mode,k)];r1=by_coin['i1'][(mode,k)]
    assert np.array_equal(r0['test_ids'],r1['test_ids'])
    ari=float(adjusted_rand_score(r0['pred'],r1['pred']))
    counts=np.bincount(r0['pred'].astype(int)*k+r1['pred'].astype(int),minlength=k*k).reshape(k,k)
    rows.append({'fold':f,'unit':unit,'method':mode,'k':k,'n_matched_heldout_objects':len(r0['pred']),
        'ari_i0_vs_i1':ari,'contingency_i0_rows_i1_columns':json.dumps(counts.tolist(),separators=(',',':')),
        'note':'separate fits; cluster IDs are fold-local and compared only by ARI/contingency on matched heldout objects'})


def stability_for_coin(arrays, coin, scales, anchor_seq, train_seq, seed, modes=MODES):
    results={}
    rng=np.random.default_rng(seed)
    n_resample=min(CFG['stability']['resampled_sequences'],len(train_seq))
    for unit in UNITS:
        seq=np.asarray(arrays[f'{unit}_seq']);fold=np.asarray(arrays[f'{unit}_fold'])
        profiles_all=arrays[f'{unit}_profiles'];rv_all=arrays[f'{unit}_rv_by_scale']
        anchor_ids=np.flatnonzero(np.isin(seq,anchor_seq))
        pred_by={(mode,k):[] for mode in modes for k in (2,3,4)}
        for b in range(CFG['stability']['sequence_subsamples']):
            chosen=np.sort(rng.choice(train_seq,size=n_resample,replace=False))
            train_ids_all=np.flatnonzero(np.isin(seq,chosen))
            sample_seed=seed+10_000+b
            fit_ids=choose_fit_ids(train_ids_all,seq,unit,sample_seed)
            rv_scale=rv_all[0,:,RVS[coin]]
            profiles=profiles_all[:,CHANNELS[coin],:]
            scales_coin=scales[:4] if coin=='i0' else scales[4:]
            sil_ids=np.empty(0,dtype=int)
            # Use a common seed for the two coin-specific fits and both feature views.
            fitted=fit_scope(profiles,rv_scale,scales_coin,fit_ids,anchor_ids,sil_ids,sample_seed,modes=modes)
            for mode in modes:
                for k in (2,3,4):pred_by[(mode,k)].append(fitted[(mode,k)]['pred'].astype(np.int16))
        for (mode,k),labels in pred_by.items():
            ari=[adjusted_rand_score(labels[i],labels[j]) for i in range(len(labels)) for j in range(i+1,len(labels))]
            results[f'{unit}_{mode}_k{k}']={'n_sequence_subsamples':len(labels),'n_common_anchor_objects':int(len(anchor_ids)),
                'pairwise_ARI_median':float(np.median(ari)),'pairwise_ARI_q05':float(np.quantile(ari,.05)),
                'interpretation':'descriptive stability across whole-sequence subsamples on shared anchor sequences'}
    return results


def run_full():
    summary,pilot,arrays,scales_by_fold,full_scales,h8_runner_sha,h8_config_sha=validate_cache()
    if OUT.exists():raise FileExistsError(f'refusing to overwrite existing H9 output: {OUT}')
    required=int(CFG['resources']['min_free_disk_gb']*1024**3)
    free=shutil.disk_usage(OUT.parent).free
    assert free>=required,f'insufficient disk: free={free}, required={required}'
    OUT.mkdir(parents=True); marker=OUT/'.running';marker.write_text('H9 is incomplete while this marker exists.\n')
    t0=time.time()
    # Use the validated H8 memmaps directly; they are not rewritten or copied.
    data_arrays=arrays
    seq_all=np.asarray(data_arrays['batch_seq']);fold_all=np.asarray(data_arrays['batch_fold'])
    groups_by_seq={int(sid):ix for ix,sid in enumerate(seq_all)}
    anchor_seq=np.asarray(summary['stability_common_anchor']['anchor_seq_ix'],dtype=np.int64)
    assert len(anchor_seq)==CFG['stability']['anchor_sequences']
    assert set(anchor_seq).issubset(set(seq_all[fold_all==0]))
    stability_train_seq=np.unique(seq_all[fold_all!=0])
    scales0=np.asarray(scales_by_fold[0])
    audit_plan=raw_audit_plan(seq_all,fold_all,groups_by_seq)
    pf=pq.ParquetFile(DATA)
    assert pf.num_row_groups==len(seq_all)
    # Fit only fold-0 W1 branches first, then audit each coin against exact empirical W1.
    prefit={};audit_records=[]
    for unit in UNITS:
        profiles,rv,seq,fold=feature_arrays(data_arrays,unit,'i0',0)
        train_ids_all=np.flatnonzero(fold!=0);test_ids=np.flatnonzero(fold==0)
        fit_seed=SEED+unit_index(unit)*100+7
        fit_ids=choose_fit_ids(train_ids_all,seq,unit,fit_seed)
        sil_ids=silhouette_ids(test_ids,seq,fit_seed+91)
        for coin in COINS:
            p,r,_,_=feature_arrays(data_arrays,unit,coin,0)
            scales_coin=scales0[:4] if coin=='i0' else scales0[4:]
            out=fit_scope(p,r,scales_coin,fit_ids,test_ids,sil_ids,fit_seed,modes=('w1',))
            prefit[(unit,coin)]=out
            audit_records.extend(exact_grid_audit(pf,coin,unit,scales_coin,out,audit_plan,seq,
                                                   data_arrays['window_index'] if unit=='window' else None,
                                                   CFG['cache']['window_grid'] if unit=='window' else CFG['cache']['batch_grid'],
                                                   groups_by_seq))
    audit_status={coin:all(x['gate_passed'] for x in audit_records if x['coin']==coin) for coin in COINS}
    dump_json(OUT/'w1_exact_audit.json',{'status_by_coin':audit_status,'criteria':{'spearman_min':CFG['audit']['rank_correlation_min'],'assignment_agreement_min':CFG['audit']['assignment_agreement_min']},'records':audit_records})
    # If either W1 gate fails, keep the audit record and exclude that W1 branch; do not alter grids.
    cv_metrics=[];cv_labels={};fold_cross_rows=[]
    valid_modes={(coin,mode) for coin in COINS for mode in MODES if mode!='w1' or audit_status[coin]}
    for unit in UNITS:
        for coin,mode in valid_modes:
            n=len(data_arrays[f'{unit}_seq'])
            for k in K_VALUES:
                cv_labels[(unit,coin,mode,k)]=np.full(n,255,dtype=np.uint8)
        for f in range(5):
            test_fold=np.asarray(data_arrays[f'{unit}_fold'])
            seq=np.asarray(data_arrays[f'{unit}_seq'])
            train_ids_all=np.flatnonzero(test_fold!=f);test_ids=np.flatnonzero(test_fold==f)
            train_seq=np.unique(seq[train_ids_all]);test_seq=np.unique(seq[test_ids])
            fit_seed=SEED+f*100+unit_index(unit)*100+7
            fit_ids=choose_fit_ids(train_ids_all,seq,unit,fit_seed)
            sil_ids=silhouette_ids(test_ids,seq,fit_seed+91)
            by_coin={}
            for coin in COINS:
                p,rv,_,_=feature_arrays(data_arrays,unit,coin,f)
                scales_coin=scales_by_fold[f,:4] if coin=='i0' else scales_by_fold[f,4:]
                modes_to_fit=tuple(m for m in MODES if (coin,m) in valid_modes)
                # Same sampled objects and seed are supplied to both coin models.
                fitted=fit_scope(p,rv,scales_coin,fit_ids,test_ids,sil_ids,fit_seed,modes=modes_to_fit)
                by_coin[coin]=fitted
                if f==0 and 'w1' in modes_to_fit:
                    assert np.array_equal(fitted[('w1',2)]['train_ids'],prefit[(unit,coin)][('w1',2)]['train_ids'])
                for mode in MODES:
                    if (coin,mode) not in valid_modes:continue
                    mode_results={(m,k):r for (m,k),r in fitted.items() if m==mode}
                    for (_, k), r in mode_results.items():
                        cv_labels[(unit,coin,mode,k)][test_ids]=r['pred'].astype(np.uint8)
                    make_metrics(cv_metrics,f,unit,coin,seq,train_seq,test_seq,mode_results)
                del p,rv
            for mode in MODES:
                if ('i0',mode) not in valid_modes or ('i1',mode) not in valid_modes:continue
                for k in K_VALUES:
                    cv_cross_coin(fold_cross_rows,f,unit,k,mode,by_coin)
            print(f'CV fold={f} unit={unit} complete',flush=True)
    for key,labels in cv_labels.items():assert np.all(labels!=255),f'missing OOF labels: {key}'
    write_csv(OUT/'heldout_metrics.csv',cv_metrics)
    write_csv(OUT/'cross_coin_metrics.csv',fold_cross_rows)

    # Separate all-TRAIN descriptive models use H8's all-training scale (index 5).
    full_labels={};full_profiles=[];fullfit={}
    for unit in UNITS:
        seq=np.asarray(data_arrays[f'{unit}_seq']);profiles_all=data_arrays[f'{unit}_profiles'];rv_all=data_arrays[f'{unit}_rv_by_scale']
        n=len(seq);ids=np.arange(n);fit_seed=SEED+9000+unit_index(unit)*100
        fit_ids=choose_fit_ids(ids,seq,unit,fit_seed);sil_ids=np.empty(0,dtype=int)
        for coin in COINS:
            profiles=profiles_all[:,CHANNELS[coin],:]
            rv=rv_all[5,:,RVS[coin]]
            scales_coin=full_scales[:4] if coin=='i0' else full_scales[4:]
            modes_to_fit=tuple(m for m in MODES if (coin,m) in valid_modes)
            fitted=fit_scope(profiles,rv,scales_coin,fit_ids,ids,sil_ids,fit_seed,modes=modes_to_fit)
            for mode in MODES:
                if (coin,mode) not in valid_modes:continue
                for k in K_VALUES:
                    r=fitted[(mode,k)];lab=r['pred'].astype(np.uint8)
                    full_labels[(unit,coin,mode,k)]=lab
                    fullfit[(unit,coin,mode,k)]={'med_profiles':r['med_profiles'],'med_ids':r['med_ids']}
                    for cl,mid in enumerate(r['med_ids']):
                        if mode=='w1':
                            grid=CFG['cache']['window_grid'] if unit=='window' else CFG['cache']['batch_grid']
                            for ch in range(4):
                                for qi,val in enumerate(r['med_profiles'][cl,ch]):
                                    full_profiles.append({'unit':unit,'coin':coin,'method':mode,'k':k,'cluster':cl,
                                        'medoid_seq_ix':int(seq[mid]),'window_index':int(data_arrays['window_index'][mid]) if unit=='window' else None,
                                        'channel':f'{coin}_dv{ch}','quantile_grid_index':qi,
                                        'quantile_probability':float((qi+.5)/grid),'value':float(val),'feature':'raw_dv'})
                        else:
                            for fi,name in enumerate((f'{coin}_R',f'{coin}_V')):
                                full_profiles.append({'unit':unit,'coin':coin,'method':mode,'k':k,'cluster':cl,
                                    'medoid_seq_ix':int(seq[mid]),'window_index':int(data_arrays['window_index'][mid]) if unit=='window' else None,
                                    'channel':name,'quantile_grid_index':None,'quantile_probability':None,
                                    'value':float(r['med_profiles'][cl,fi]),'feature':'R_V'})
            del profiles,rv
    np.savez_compressed(OUT/'cv_labels.npz',**{f'{u}_{c}_{m}_k{k}':a for (u,c,m,k),a in cv_labels.items()})
    np.savez_compressed(OUT/'full_fit_labels.npz',**{f'{u}_{c}_{m}_k{k}':a for (u,c,m,k),a in full_labels.items()})
    write_csv(OUT/'cluster_profiles.csv',full_profiles)
    write_csv(OUT/'sequence_folds.csv',[{'row_group_index':i,'seq_ix':int(sid),'fold':int(fold_all[i])} for i,sid in enumerate(seq_all)])

    # Per-coin batch/window composition and agreement summaries from descriptive all-TRAIN labels.
    composition_rows=[];composition_summary=[]
    for coin in COINS:
        for mode in MODES:
            if (coin,mode) not in valid_modes:continue
            for k in (2,3,4):
                batch=full_labels[('batch',coin,mode,k)];windows=full_labels[('window',coin,mode,k)]
                rows=[];dominant=[];entropy=[]
                for ix,sid in enumerate(seq_all):
                    labs=windows[ix*200:(ix+1)*200];counts=np.bincount(labs,minlength=k).astype(float);p=counts/counts.sum()
                    dom=int(np.argmax(counts));ent=float(-np.sum(p[p>0]*np.log(p[p>0])))
                    row={'seq_ix':int(sid),'batch_cluster':int(batch[ix]),'dominant_window_cluster':dom,
                        'window_cluster_entropy':ent,'dominant_window_prevalence':float(p.max()),
                        'window_cluster_proportions':json.dumps(p.tolist(),separators=(',',':'))}
                    rows.append(row);dominant.append(dom);entropy.append(ent)
                ari=float(adjusted_rand_score(batch,dominant))
                composition_summary.append({'coin':coin,'method':mode,'k':k,'ARI_batch_vs_dominant_window':ari,
                    'mean_window_entropy':float(np.mean(entropy)),'median_window_entropy':float(np.median(entropy)),
                    'zero_entropy_sequences':int(np.sum(np.asarray(entropy)==0)),
                    'median_dominant_window_share':float(np.median([r['dominant_window_prevalence'] for r in rows]))})
                for r in rows:r.update({'coin':coin,'method':mode,'k':k})
                write_csv(OUT/f'window_composition_{coin}_{mode}_k{k}.csv',rows)
                composition_rows.extend(rows)
    write_csv(OUT/'batch_window_comparison.csv',composition_summary)

    # Sequence subsamples and anchor sets match H8 exactly; same selected sequence IDs/sample seeds for both coins.
    stability={}
    for coin in COINS:
        modes_to_fit=tuple(m for m in MODES if (coin,m) in valid_modes)
        coin_result=stability_for_coin(data_arrays,coin,scales_by_fold[0],anchor_seq,stability_train_seq,SEED+5000,modes_to_fit)
        for key,value in coin_result.items():stability[f'{coin}_{key}']=value

    # Heldout cross-coin comparisons are fold-local. Save full contingency matrices per fold.
    counts_full=[]
    cross_labels={}
    for row in fold_cross_rows:
        matrix=np.asarray(json.loads(row['contingency_i0_rows_i1_columns']))
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                counts_full.append({'fold':row['fold'],'unit':row['unit'],'method':row['method'],'k':row['k'],
                    'i0_cluster':i,'i1_cluster':j,'n_matched_objects':int(matrix[i,j])})
    write_csv(OUT/'cross_coin_contingencies.csv',counts_full)

    # Cluster prevalence across all TRAIN objects for the separate descriptive fits.
    sizes=[]
    for (unit,coin,mode,k),lab in full_labels.items():
        seq=np.asarray(data_arrays[f'{unit}_seq'])
        for cl in range(k):
            mask=lab==cl
            sizes.append({'unit':unit,'coin':coin,'method':mode,'k':k,'cluster':cl,'n_objects':int(mask.sum()),
                'prevalence':float(mask.mean()),'n_sequences':int(np.unique(seq[mask]).size)})
    write_csv(OUT/'full_fit_cluster_sizes.csv',sizes)

    # Images from the saved features/labels, with independent coin axes.
    make_figures(data_arrays,full_labels,fullfit,composition_summary)
    source_stat=DATA.stat()
    # H9 only read a small set of row groups for the exact W1 audit; verify source size did not change.
    assert source_stat.st_size==summary['source_size_bytes']
    report={
        'status':'full_train_complete','source':str(DATA),'source_sha256':summary['source_sha256_before'],
        'source_hash_validation':'current file SHA-256 verified during H9 preflight; unchanged source size after sampled audit reads',
        'h8_cache':str(H8_FULL),'h8_cache_status':summary['status'],'h8_cache_source_sha256':summary['source_sha256_before'],
        'h8_runner_sha256':h8_runner_sha,'h8_config_sha256':h8_config_sha,
        'h9_runner_sha256':file_sha256(Path(__file__)),'h9_config_sha256':file_sha256(CONFIG_PATH),
        'seed':SEED,'data':summary['data'],'folds':summary['folds'],'scales_by_heldout_fold':scales_by_fold.tolist(),
        'full_fit_scales':full_scales.tolist(),'cache_shapes':{k:list(v.shape) for k,v in arrays.items()},
        'branches':{f'{c}_{m}':('valid' if (c,m) in valid_modes else 'excluded_after_W1_exact_audit_gate_failure') for c in COINS for m in MODES},
        'w1_audit':{'gate_by_coin':audit_status,'records':audit_records,'criteria':{'spearman_min':CFG['audit']['rank_correlation_min'],'assignment_agreement_min':CFG['audit']['assignment_agreement_min']}},
        'heldout_metrics':cv_metrics,'cross_coin_metrics':fold_cross_rows,'composition_summary':composition_summary,
        'full_fit_cluster_sizes':sizes,'stability_same_h8_anchors_and_subsamples':stability,
        'cv_label_metadata':{'path':'cv_labels.npz','meaning':'out-of-fold by whole sequence; IDs are fold-local per coin/method and must not be pooled as aligned labels',
          'full_fit_path':'full_fit_labels.npz','full_fit_meaning':'separate descriptive all-TRAIN fits'},
        'cache_note':'H8 feature memmaps were opened read-only; H8 files were not modified.',
        'runtime':{'python':__import__('sys').version.split()[0],
          'packages':H8.runtime_versions(),'environment':'preinstalled /opt/anaconda3 runtime; no dependencies installed'},
        'disk_budget':{'free_before_run_bytes':free,'required_free_bytes':required,'h8_cache_bytes':sum(p.stat().st_size for p in H8_FULL.rglob('*') if p.is_file())},
        'runtime_seconds':float(time.time()-t0),
    }
    dump_json(OUT/'full_summary.json',report)
    marker.unlink()
    print(f'H9 complete: {len(seq_all)} sequences; independent i0/i1 models; output {OUT}',flush=True)


def unit_index(unit):
    return 0 if unit=='batch' else 1


def make_figures(arrays,labels,fullfit,composition_summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir=OUT/'figures';figdir.mkdir(parents=True,exist_ok=True)
    for coin in COINS:
        for mode in MODES:
            if (coin,mode) not in {(c,m) for c in COINS for m in MODES}:
                continue
            for unit in UNITS:
                key=(unit,coin,mode,3)
                if key not in fullfit:continue
                med=fullfit[key]['med_profiles']
                if mode=='w1':
                    grid=(np.arange(med.shape[-1])+.5)/med.shape[-1]
                    fig,ax=plt.subplots(figsize=(8,4))
                    for j in range(3):
                        for ch in range(4):ax.plot(grid,med[j,ch],alpha=.4,label=f'c{j} ch{ch}' if ch==0 else None)
                    ax.set_xlabel('Raw dv quantile');ax.set_ylabel('Raw dv value');ax.set_title(f'{coin} W1 {unit} medoids, k=3');ax.grid(alpha=.2)
                    fig.tight_layout();fig.savefig(figdir/f'w1_medoids_{coin}_{unit}.png',dpi=140);plt.close(fig)
                else:
                    vals=np.asarray(arrays[f'{unit}_rv_by_scale'][5,:,RVS[coin]])
                    labs=labels[key];ids=np.arange(len(labs))
                    if len(ids)>20000:ids=np.random.default_rng(SEED).choice(ids,20000,replace=False)
                    fig,ax=plt.subplots(figsize=(6,5));ax.scatter(vals[ids,0],vals[ids,1],c=labs[ids],s=4,alpha=.2,cmap='tab10')
                    ax.scatter(med[:,0],med[:,1],marker='X',s=90,c=np.arange(3),cmap='tab10',edgecolor='black')
                    ax.set_xlabel(f'{coin}_R: update fraction per row transition');ax.set_ylabel(f'{coin}_V: standardized mean update magnitude');ax.set_title(f'{coin} R/V {unit}, k=3');ax.grid(alpha=.2)
                    fig.tight_layout();fig.savefig(figdir/f'rv_clusters_{coin}_{unit}.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for ax,(coin,mode) in zip(axes.flat,[(c,m) for c in COINS for m in MODES]):
        path=OUT/f'window_composition_{coin}_{mode}_k3.csv'
        if not path.exists():ax.axis('off');continue
        import pandas as pd
        comp=pd.read_csv(path);ax.scatter(comp.dominant_window_prevalence,comp.window_cluster_entropy,c=comp.batch_cluster,cmap='tab10',s=8,alpha=.6)
        ax.set_title(f'{coin} {mode.upper()} k=3');ax.set_xlabel('Dominant window share');ax.set_ylabel('Window-label entropy');ax.grid(alpha=.2)
    fig.suptitle('Batch labels and within-sequence window mixtures (descriptive)');fig.tight_layout();fig.savefig(figdir/'batch_window_mixtures_by_coin.png',dpi=140);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['full'],default='full')
    args=ap.parse_args()
    if args.stage=='full':run_full()


if __name__=='__main__':
    main()
