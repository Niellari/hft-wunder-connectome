"""H7: TRAIN-only 100-row trade-feature dynamics and cross-fitted dv W1."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
from scipy.stats import spearmanr, wasserstein_distance
import yaml

ROOT = Path(__file__).resolve().parents[4]
FIELDS = [f'i{i}_{g}{j}' for i in (0, 1) for g in ('dp', 'dv') for j in range(4)]
DV_COLS = [4, 5, 6, 7, 12, 13, 14, 15]
DV_NAMES = [FIELDS[j] for j in DV_COLS]
BLOCKS = ['i0_dp', 'i0_dv', 'i1_dp', 'i1_dv']
Q = np.array([.05, .25, .50, .75, .95])
STAT_NAMES = ['mean', 'variance', 'median', 'iqr', 'q10', 'q50', 'q90']
warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def distribution_stats(x, axis):
    q = np.quantile(x, [.10, .25, .50, .75, .90], axis=axis)
    return np.stack([np.mean(x, axis=axis), np.var(x, axis=axis), q[2],
                     q[3]-q[1], q[0], q[2], q[4]], axis=-1)


def rolling_moments(x, w):
    """All inclusive windows, float64 prefix sums, population variance."""
    x = np.asarray(x, dtype=np.float64)
    offset = x[0]
    z = x - offset
    a = np.concatenate([np.zeros_like(z[:1]), np.cumsum(z, axis=0)], axis=0)
    a2 = np.concatenate([np.zeros_like(z[:1]), np.cumsum(z*z, axis=0)], axis=0)
    m = (a[w:] - a[:-w]) / w
    v = (a2[w:] - a2[:-w]) / w - m*m
    if np.min(v) < -1e-8 * max(1., float(np.max(np.abs(v)))):
        raise AssertionError('materially negative rolling variance')
    return m + offset, np.maximum(v, 0.)


def rolling_mean(x, w=99):
    z = np.asarray(x, dtype=np.float64)
    cs = np.concatenate([np.zeros_like(z[:1]), np.cumsum(z, axis=0)], axis=0)
    return (cs[w:] - cs[:-w]) / w


def quantiles(x, axis=0):
    return np.moveaxis(np.nanquantile(x, Q, axis=axis), 0, -1)


def time_bins(x, count=200):
    # Bins summarize output endpoints; no additional batch or iid sample is created.
    edges = np.linspace(0, len(x), count + 1, dtype=int)
    return np.stack([np.nanmean(x[a:b], axis=0) for a, b in zip(edges[:-1], edges[1:])])


def ratio(num, den):
    out = np.full_like(num, np.nan, dtype=np.float64)
    good = np.isfinite(num) & np.isfinite(den)
    np.divide(num, den, out=out, where=good & (den > 0))
    cats = [good & (num > 0) & (den > 0), good & (num == 0) & (den > 0),
            good & (num > 0) & (den == 0), good & (num == 0) & (den == 0), ~good]
    counts = np.array([np.sum(c) for c in cats], dtype=np.int64)
    assert counts.sum() == len(num)
    return out, counts


def block_metrics(x, scales):
    d = np.diff(x, axis=0).reshape(-1, 4, 4)
    h = np.sum(d != 0, axis=2)
    u = h > 0
    scale = np.tile(scales, (2, 1))
    keep = scale > 0
    z = np.zeros_like(d)
    np.divide(d, scale, out=z, where=keep)
    l2 = np.sqrt(np.sum(z*z, axis=2))
    l2[:, ~keep.any(axis=1)] = np.nan
    r = rolling_mean(u)
    v = rolling_mean(l2)
    active = np.full_like(v, np.nan)
    np.divide(v, r, out=active, where=r > 0)
    valid = np.isfinite(v) & (r > 0)
    err = float(np.max(np.abs(v[valid] - (r*active)[valid]))) if valid.any() else 0.
    assert np.allclose(v[valid], (r*active)[valid], rtol=1e-12, atol=1e-12)
    assert np.all(v[(r == 0) & np.isfinite(v)] < 1e-10)
    fractions = np.stack([rolling_mean(h == k) for k in range(5)], axis=2)
    assert np.allclose(fractions.sum(axis=2), 1., atol=1e-12)
    assert np.allclose(r, 1.-fractions[:, :, 0], atol=1e-12)
    counts = np.stack([np.bincount(h[:, b], minlength=5) for b in range(4)])
    return {'R': r, 'V': v, 'V_active': active, 'H_fraction': fractions,
            'hamming_counts': counts, 'identity_error': err}


def nonoverlap(x, scales):
    windows = x.reshape(-1, 100, 16)
    delta = np.diff(windows, axis=1)
    stats = np.stack([distribution_stats(windows, 1), distribution_stats(delta, 1)], axis=2)
    ds = np.tile(scales[1], 2)
    w1 = np.full((len(windows)-1, 8, 2), np.nan)
    for typ, values in enumerate((windows, delta)):
        ordered = np.sort(values[:, :, DV_COLS], axis=1)
        raw = np.mean(np.abs(np.diff(ordered, axis=0)), axis=1)
        np.divide(raw, ds, out=w1[:, :, typ], where=ds > 0)
    return w1, stats


def references(profiles, folds):
    refs = np.empty((2, *profiles.shape[1:]), dtype=np.float32)
    for fold in (0, 1):
        train = np.flatnonzero(folds != fold)
        evaluate = np.flatnonzero(folds == fold)
        assert len(np.intersect1d(train, evaluate)) == 0
        assert len(train) + len(evaluate) == len(folds)
        # Each training batch has one equal vote at each quantile coordinate.
        for c in range(profiles.shape[1]):
            refs[fold, c] = np.median(profiles[train, c], axis=0)
    assert np.all(np.diff(refs, axis=-1) >= 0)
    return refs


def read_batch(pf, group, columns, rows):
    tab = pf.read_row_group(group, columns=columns, use_threads=True)
    assert tab.num_rows == rows
    seq = tab['seq_ix'].to_numpy(zero_copy_only=False)
    step = tab['step_in_seq'].to_numpy(zero_copy_only=False)
    assert np.all(seq == seq[0])
    assert np.array_equal(step, np.arange(rows, dtype=np.int32))
    if 'need_prediction' in columns:
        need = tab['need_prediction'].to_numpy(zero_copy_only=False)
        assert np.array_equal(need, np.arange(rows) >= 99)
    return tab, int(seq[0])


def matrix(tab, fields):
    return np.column_stack([tab[c].to_numpy(zero_copy_only=False) for c in fields]).astype(np.float64)


def summary(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {'n_batches': 0, 'q05': None, 'median': None, 'q95': None, 'iqr': None}
    q = np.quantile(x, Q)
    return {'n_batches': len(x), 'q05': float(q[0]), 'median': float(q[2]),
            'q95': float(q[4]), 'iqr': float(q[3]-q[1])}


def validate_grid(pf, profiles, scores, cfg, columns, rows, scales, folds, refs):
    """Exact empirical-to-fixed-reference W1, with fold-balanced random and tail cases."""
    rng = np.random.default_rng(cfg['experiment']['seed'])
    random_ids = set()
    reasons = {}
    for fold in (0, 1):
        eligible = np.flatnonzero(folds == fold)
        chosen = rng.choice(eligible, cfg['w1']['validation_random_batches_per_fold'], replace=False)
        random_ids.update(chosen.tolist())
        for c in range(8):
            order = eligible[np.argsort(scores[eligible, c], kind='stable')]
            tail = cfg['w1']['validation_tail_batches_per_channel_per_fold']
            for label, ids in [('low', order[:tail]), ('high', order[-tail:])]:
                for g in ids:
                    reasons.setdefault(int(g), []).append(f'fold{fold}_{DV_NAMES[c]}_{label}')
    ids = sorted(random_ids | set(reasons))
    indices = np.floor(((np.arange(profiles.shape[-1])+.5)/profiles.shape[-1])*rows).astype(int)
    records = []
    for g in ids:
        tab, seq_id = read_batch(pf, int(g), columns + DV_NAMES, rows)
        z = matrix(tab, DV_NAMES)
        assert np.isfinite(z).all()
        ordered = np.sort(z, axis=0)
        assert np.array_equal(ordered[indices].T, profiles[g])
        fold = int(folds[g])
        assert fold == g % 2
        for c, name in enumerate(DV_NAMES):
            scale = scales[fold, 1, c % 4]
            if scale <= 0:
                continue
            # The saved median quantile profile defines a uniform 2048-atom reference.
            exact_raw = float(wasserstein_distance(ordered[:, c], refs[fold, c]))
            grid_raw = float(np.mean(np.abs(profiles[g, c]-refs[fold, c])))
            grid_scaled = grid_raw / scale
            assert np.isclose(grid_scaled, scores[g, c], rtol=1e-12, atol=1e-12)
            error = abs(grid_raw-exact_raw)/scale
            records.append({'seq_ix': seq_id, 'row_group': g, 'evaluation_fold': fold,
                'reference_training_fold': 1-fold, 'uniform_random': g in random_ids,
                'extreme_case': g in reasons, 'extreme_reasons': ';'.join(reasons.get(g, [])),
                'channel': name, 'empirical_samples': rows, 'reference_atoms': profiles.shape[-1],
                'exact_W1_raw_units': exact_raw, 'grid_W1_raw_units': grid_raw,
                'exact_W1_standardized': exact_raw/scale, 'grid_W1_standardized': grid_scaled,
                'absolute_error_standardized': error,
                'relative_error': abs(grid_raw-exact_raw)/exact_raw if exact_raw>0 else None})
    return records, len(ids), len(records)


def validation_summary(records, grid_size, sample_batches):
    def describe(values):
        result = summary(values)
        result['n_comparisons'] = result.pop('n_batches')
        return result
    def errors(subset):
        return {'n_comparisons': len(subset),
            'absolute_standardized_error': describe([r['absolute_error_standardized'] for r in subset]),
            'relative_error': describe([r['relative_error'] for r in subset]),
            'max_absolute_standardized_error': max(r['absolute_error_standardized'] for r in subset)}
    result = {'method': 'exact empirical ECDF (20000 points) to saved other-fold median quantile reference (uniform atoms)',
        'grid_size': grid_size, 'sample_batches': sample_batches,
        'sample_reference_comparisons': len(records),
        'selection': 'uniform random batches sampled independently within each fold, plus per-fold/channel low/high score extremes; sorted only for IO',
        'coverage': {'reference_fixed': True, 'reference_grid_discretization_validated': False},
        **errors(records),
        'uniform_random_only': errors([r for r in records if r['uniform_random']]),
        'extreme_cases_only': errors([r for r in records if r['extreme_case']]),
        'per_channel': {name: errors([r for r in records if r['channel']==name]) for name in DV_NAMES}}
    return result


def add_reporting_summaries(result, moments):
    result['full_run_code_sha256'] = result['code_sha256']
    result['full_run_config_sha256'] = result['config_sha256']
    result['current_code_sha256'] = result['code_sha256']
    result['current_config_sha256'] = result['config_sha256']
    result['rolling_ratio_report'] = {}
    for idx, name in enumerate(('dp_R_i0_over_i1', 'dp_V_i0_over_i1', 'dv_R_i0_over_i1', 'dv_V_i0_over_i1')):
        counts = result['accounting']['ratio_category_counts'][idx]
        total = sum(counts)
        result['rolling_ratio_report'][name] = {
            'equal_batch_distribution_of_within_batch_median': result['rolling_metrics_equal_batch'][name],
            'valid_ratio_windows': counts[0]+counts[1], 'all_output_windows': total,
            'denominator_positive_fraction': (counts[0]+counts[1])/total,
            'denominator_zero_fraction': (counts[2]+counts[3])/total,
            'window_category_counts': dict(zip(result['definitions']['ratio_categories'], counts)),
            'window_category_fractions': dict(zip(result['definitions']['ratio_categories'], [x/total for x in counts]))}
    result['rolling_dv_moments'] = {}
    for col, name in zip(DV_COLS, DV_NAMES):
        result['rolling_dv_moments'][name] = {}
        for typ, tname in enumerate(('raw', 'within_window_difference')):
            result['rolling_dv_moments'][name][tname] = {}
            for met, mname in enumerate(('mean', 'population_variance')):
                z = summary(moments[:, col, typ, met, 2])
                z['median_within_batch_IQR'] = float(np.median(moments[:, col, typ, met, 3]-moments[:, col, typ, met, 1]))
                result['rolling_dv_moments'][name][tname][mname] = z


def run(config_path, limit=None, resume_profiles=False):
    cfg = yaml.safe_load(Path(config_path).read_text())
    source = Path(os.environ[cfg['data']['train_env_var']]).expanduser().resolve()
    out = ROOT / cfg['output']['directory']
    if out.exists() and not resume_profiles:
        raise FileExistsError(f'refusing to overwrite {out}')
    started = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    stat0 = source.stat()
    print('H7 source SHA256 before scan', flush=True)
    hash0 = sha256(source)
    assert hash0 == cfg['data']['expected_sha256']
    pf = pq.ParquetFile(source)
    n = cfg['experiment']['expected_batches']
    rows = cfg['experiment']['rows_per_batch']
    assert pf.num_row_groups == n and pf.metadata.num_rows == n*rows
    if limit:
        n = min(limit, n)
    pfields = [f'i{i}_p{j}' for i in (0,1) for j in range(22)]
    columns = ['seq_ix', 'step_in_seq']
    if 'need_prediction' in pf.schema_arrow.names:
        columns.append('need_prediction')
    assert pf.schema_arrow.field('seq_ix').type == pa.int32()
    assert pf.schema_arrow.field('step_in_seq').type == pa.int32()
    for name in FIELDS + pfields:
        assert pf.schema_arrow.field(name).type == pa.float32()
    out.mkdir(parents=True, exist_ok=resume_profiles)
    folds = np.arange(n) % 2
    seq_ids = np.empty(n, dtype=np.int32)
    k = cfg['w1']['quantile_grid_size']
    probabilities = (np.arange(k)+.5)/k
    indices = np.floor(probabilities*rows).astype(int)
    profiles = np.empty((n, 8, k), dtype=np.float32)
    dv_stats = np.empty((n,8,7))
    ss = np.zeros((2,2,2,4))
    nonfinite = np.zeros((n,60), dtype=np.int64)
    pass1 = time.monotonic()
    print(f'H7 pass1 START: {n} batches; fold=row_group%2', flush=True)
    for g in range(0 if resume_profiles else n):
        tab, seq_ids[g] = read_batch(pf, g, columns + FIELDS, rows)
        x = matrix(tab, FIELDS)
        nonfinite[g,:16] = (~np.isfinite(x)).sum(axis=0)
        if nonfinite[g,:16].any():
            raise AssertionError(f'nonfinite trade features: row group {g}')
        d = np.diff(x, axis=0).reshape(rows-1,2,2,4)
        ss[folds[g]] += np.mean(d*d, axis=0)
        ordered = np.sort(x[:,DV_COLS], axis=0)
        profiles[g] = ordered[indices].T
        dv_stats[g] = distribution_stats(x[:,DV_COLS], axis=0)
        if (g+1)%500 == 0 or g+1 == n:
            print(f'H7 pass1 {g+1}/{n}; elapsed={time.monotonic()-pass1:.1f}s', flush=True)
    if resume_profiles:
        recovery=json.loads((out/'recovery.json').read_text())
        assert recovery['source_sha256']==hash0
        assert recovery['config_sha256']==sha256(config_path)
        assert recovery['batch_profiles_sha256']==sha256(out/'batch_profiles.npz')
        cache=np.load(out/'batch_profiles.npz')
        seq_ids=cache['seq_ix']; cached_folds=cache['fold']
        assert np.array_equal(folds,cached_folds)
        profiles=cache['profiles']; dv_stats=cache['dv_batch_stats']
        scales=cache['scales']; refs=cache['reference']; scores=cache['batch_W1_to_other_fold']
        assert profiles.shape==(n,8,k) and np.all(np.diff(refs,axis=-1)>=0)
        assert len(np.unique(seq_ids))==n
        print('H7 verified recovery: same source/config/profile hashes and deterministic folds',flush=True)
    else:
        assert len(np.unique(seq_ids)) == n
        scales = np.empty((2,2,4))
        for fold in (0,1):
            train_fold = 1-fold
            train_ids = np.flatnonzero(folds == train_fold)
            assert not np.any(folds[train_ids] == fold)
            scales[fold] = np.sqrt(np.mean(ss[train_fold]/len(train_ids), axis=0))
        refs = references(profiles, folds)
        scores = np.empty((n,8))
        for fold in (0,1):
            ds = np.tile(scales[fold,1],2)
            ids = np.flatnonzero(folds == fold)
            for g in ids:
                distance = np.mean(np.abs(profiles[g]-refs[fold]), axis=1)
                scores[g] = np.divide(distance, ds, out=np.full(8,np.nan), where=ds > 0)
        np.savez(out/'batch_profiles.npz', profiles=profiles, reference=refs,
                 probabilities=probabilities, seq_ix=seq_ids, fold=folds,
                 scales=scales, dv_batch_stats=dv_stats, batch_W1_to_other_fold=scores)
    print(f'H7 pass1 COMPLETE: {time.monotonic()-pass1:.1f}s; opposite-fold references exclude evaluation batches', flush=True)
    validations, v_batches, v_pairs = validate_grid(pf, profiles, scores, cfg, columns, rows, scales, folds, refs)
    with (out/'quantile_W1_validation.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(validations[0])); w.writeheader(); w.writerows(validations)
    del profiles

    metric_names = ([f'{b}_{m}' for m in ('R','V','V_active') for b in BLOCKS]
                    + [f'{b}_H{k}' for b in BLOCKS for k in range(5)]
                    + [f'{g}_{m}_i0_over_i1' for g in ('dp','dv') for m in ('R','V')]
                    + [f'i{i}_{m}' for i in (0,1) for m in ('E_common_mean','E_common_median','dc_mean','dc_median')])
    nm = len(metric_names)
    mq = np.empty((n,nm,5))
    mt = np.empty((n,200,nm), dtype=np.float32)
    rmq = np.empty((n,16,2,2,5))
    rmt = np.empty((n,200,16,2,2), dtype=np.float32)
    nsq = np.empty((n,16,2,7,5))
    nw = np.empty((n,199,8,2), dtype=np.float32)
    hc = np.zeros((n,4,5), dtype=np.int64)
    ratio_counts = np.empty((n,4,5), dtype=np.int64)
    assoc = np.full((n,2,8), np.nan)
    energy_errors = np.zeros(n)
    block_errors = np.zeros(n)
    moment_errors = np.zeros(n)
    common_share = np.empty((n,2))
    noutputs = 0
    pass2 = time.monotonic()
    print(f'H7 pass2 START: {n} batches; 19,901 output windows per batch', flush=True)
    for g in range(n):
        tab, sid = read_batch(pf,g,columns+FIELDS+pfields,rows)
        assert sid == seq_ids[g]
        x = matrix(tab,FIELDS)
        p = matrix(tab,pfields)
        nonfinite[g,16:] = (~np.isfinite(p)).sum(axis=0)
        assert np.isfinite(x).all() and np.isfinite(p).all()
        scale = scales[folds[g]]
        b = block_metrics(x,scale)
        hc[g] = b['hamming_counts']
        block_errors[g] = b['identity_error']
        pieces = [b['R'], b['V'], b['V_active'], b['H_fraction'].reshape(-1,20)]
        ri = 0
        for j in (0,1):
            for met in ('R','V'):
                rr, cc = ratio(b[met][:,j],b[met][:,j+2])
                pieces.append(rr[:,None]); ratio_counts[g,ri] = cc; ri += 1
        ec_for_assoc = []
        for i in (0,1):
            z = p[:,22*i:22*(i+1)]
            dp = np.diff(z,axis=0)
            dc = np.diff(z.mean(axis=1))
            ec = 22*dc*dc
            dh = (dp[:,11:].mean(axis=1)-dp[:,:11].mean(axis=1))/2
            residual = dp.copy()
            residual[:,:11] -= dp[:,:11].mean(axis=1)[:,None]
            residual[:,11:] -= dp[:,11:].mean(axis=1)[:,None]
            direct = np.sum(dp*dp,axis=1)
            decomposed = ec+22*dh*dh+np.sum(residual*residual,axis=1)
            error = np.abs(direct-decomposed)/np.maximum(direct,1.)
            assert np.allclose(direct,decomposed,rtol=1e-9,atol=1e-11)
            energy_errors[g] = max(energy_errors[g],float(error.max()))
            common_share[g,i] = ec.sum()/direct.sum() if direct.sum()>0 else np.nan
            ecm = rolling_mean(ec)
            ecd = pd.Series(ec).rolling(99).median().to_numpy()[98:]
            dcm = rolling_mean(dc)
            dcd = pd.Series(dc).rolling(99).median().to_numpy()[98:]
            pieces.extend([v[:,None] for v in (ecm,ecd,dcm,dcd)])
            ec_for_assoc.append(ecm)
        metrics = np.concatenate(pieces,axis=1)
        assert metrics.shape == (rows-99,nm)
        noutputs += len(metrics)
        mq[g] = quantiles(metrics)
        mt[g] = time_bins(metrics)
        variations = np.column_stack([b['R'],b['V']])
        for i in (0,1):
            a = ec_for_assoc[i]
            for j in range(8):
                z = variations[:,j]
                if np.std(a)>0 and np.std(z)>0:
                    assoc[g,i,j] = np.corrcoef(a,z)[0,1]
        for typ, arr in enumerate((x,np.diff(x,axis=0))):
            mean,var = rolling_moments(arr,100 if typ==0 else 99)
            moment = np.stack([mean,var],axis=2)
            rmq[g,:,typ] = quantiles(moment)
            rmt[g,:,:,typ] = time_bins(moment)
            # Direct real-data arithmetic check, including both window boundaries.
            w = 100 if typ==0 else 99
            for a in (0,1,99,len(mean)//2,len(mean)-1):
                actual = arr[a:a+w]
                dm,dv = actual.mean(axis=0),actual.var(axis=0)
                err = max(float(np.max(np.abs(dm-mean[a])/np.maximum(abs(dm),1.))),
                          float(np.max(np.abs(dv-var[a])/np.maximum(abs(dv),1.))))
                moment_errors[g] = max(moment_errors[g],err)
                assert np.allclose(dm,mean[a],atol=1e-8,rtol=1e-7)
                assert np.allclose(dv,var[a],atol=1e-8,rtol=1e-7)
        nw[g], stats = nonoverlap(x,scale)
        nsq[g] = quantiles(stats)
        assert hc[g].sum()==4*(rows-1)
        if (g+1)%500==0 or g+1==n:
            print(f'H7 pass2 {g+1}/{n}; elapsed={time.monotonic()-pass2:.1f}s',flush=True)
    assert noutputs==n*19901
    np.savez(out/'window_aggregates.npz',seq_ix=seq_ids,fold=folds,
             metric_names=np.array(metric_names),metrics_quantiles=mq,metrics_trajectories=mt,
             rolling_moments_quantiles=rmq,rolling_moments_trajectories=rmt,
             nonoverlap_distribution_quantiles=nsq,nonoverlap_W1=nw,
             hamming_counts=hc,ratio_category_counts=ratio_counts,
             common_association=assoc,common_share=common_share,
             moment_identity_error=moment_errors,block_identity_error=block_errors,
             energy_identity_error=energy_errors,nonfinite_counts=nonfinite)
    print('H7 source SHA256 after scan',flush=True)
    stat1=source.stat(); hash1=sha256(source)
    assert (stat0.st_size,stat0.st_mtime_ns,hash0)==(stat1.st_size,stat1.st_mtime_ns,hash1)
    result={'recovery':json.loads((out/'recovery.json').read_text()) if resume_profiles else None,'status':'COMPLETE','started_utc':started,'finished_utc':datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds':time.monotonic()-start,'pass1_seconds':recovery['pass1_seconds'] if resume_profiles else pass2-pass1,
            'resume_pre_pass2_seconds':pass2-pass1 if resume_profiles else None,
            'pass2_seconds':time.monotonic()-pass2,
            'runtime':{m.__name__:m.__version__ for m in (np,pd,pa,scipy,yaml)},
            'python':sys.version.split()[0],
            'source':{'env_var':cfg['data']['train_env_var'],'sha256':hash0,'size_bytes':stat1.st_size,
                      'mtime_ns':stat1.st_mtime_ns,'batches':n,'rows_per_batch':rows,
                      'selected_fields':FIELDS+pfields,'need_prediction_read':'need_prediction' in columns,
                      'targets_read':False,'VALID_read':False,'is_scored_used':False},
            'code_sha256':sha256(Path(__file__)),'config_sha256':sha256(config_path),
            'window':{'raw_rows':100,'internal_differences':99,'endpoints':[99,19999],
                      'outputs_per_batch':19901,'total_outputs':noutputs,'trajectory_bins':200,
                      'nonoverlap_windows_per_batch':200,'W1_comparisons_per_batch':199},
            'folds':{'assignment':'row_group_index % 2; shuffled storage split, not clock time',
                     'sizes':[int(np.sum(folds==f)) for f in (0,1)],
                     'scales_for_evaluation_fold':scales.tolist(),
                     'reference':'coordinate-wise median inverse-ECDF quantile profile from opposite fold; equal batch weights',
                     'self_inclusion':False},
            'definitions':{'metric_names':metric_names,'summary_quantiles':Q.tolist(),'stat_names':STAT_NAMES,
                           'fields':FIELDS,'dv_fields':DV_NAMES,'sample_types':['raw','within_window_difference'],
                           'ratio_categories':['both_positive','numerator_zero_denominator_positive',
                              'numerator_positive_denominator_zero','both_zero','invalid'],
                           'variation':'mean per-transition standardized block L2; zeros included; V=R*V_active',
                           'scale':'opposite-fold RMS increments, pooled equally over instruments by group/index',
                           'zero_scale_policy':'omit coordinate from standardized distances; flag/count; no epsilon'},
            'accounting':{'unique_seq_ids':len(np.unique(seq_ids)),'nonfinite':int(nonfinite.sum()),
                          'zero_scales':int(np.sum(scales==0)),
                          'hamming_counts':{b:hc[:,j].sum(axis=0).tolist() for j,b in enumerate(BLOCKS)},
                          'ratio_category_counts':ratio_counts.sum(axis=0).tolist(),
                          'max_V_identity_error':float(block_errors.max()),
                          'max_moment_normalized_error':float(moment_errors.max()),
                          'max_energy_normalized_error':float(energy_errors.max())},
            'rolling_metrics_equal_batch':{name:summary(mq[:,j,2]) for j,name in enumerate(metric_names)},
            'full_batch_dv_W1':{name:summary(scores[:,c]) for c,name in enumerate(DV_NAMES)},
            'local_dv_W1':{name:{typ:summary(np.median(nw[:,:,c,j],axis=1)) for j,typ in enumerate(('raw','difference'))}
                           for c,name in enumerate(DV_NAMES)},
            'common_association_equal_batch':{f'i{i}':{f'{b}_{met}':summary(assoc[:,i,j+4*m])
                  for m,met in enumerate(('R','V')) for j,b in enumerate(BLOCKS)} for i in (0,1)},
            'quantile_grid_validation':validation_summary(validations,k,v_batches),
            'limits':['No clustering, router, targets, participant identification, clock-time interpretation or null hypothesis test.',
                      'Full-batch W1 is retrospective; not a 100-row online inference input.',
                      'Quantile-grid W1-to-reference is approximate; local equal-size W1 is exact.',
                      'Batch, not overlapping windows, is the descriptive unit. Quantiles are not confidence intervals.']}
    # Produce source-unit W1 and distribution-shape associations for interpretability.
    result['full_batch_dv_W1_shape_association']={}
    for c,name in enumerate(DV_NAMES):
        result['full_batch_dv_W1_shape_association'][name]={
            stat:float(spearmanr(scores[:,c],dv_stats[:,c,j]).statistic)
            for j,stat in enumerate(STAT_NAMES) if stat in ('mean','variance','iqr','median')}
    add_reporting_summaries(result,rmq)
    def json_safe(obj):
        if isinstance(obj,dict):
            return {key:json_safe(value) for key,value in obj.items()}
        if isinstance(obj,list):
            return [json_safe(value) for value in obj]
        if isinstance(obj,float) and not np.isfinite(obj):
            return None
        return obj
    result=json_safe(result)
    with (out/'summary.json').open('w') as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    with (out/'batch_dv_W1.csv').open('w',newline='') as f:
        names=['seq_ix','row_group','fold']+[f'{name}_W1' for name in DV_NAMES]
        w=csv.writer(f); w.writerow(names)
        w.writerows([[int(seq_ids[g]),g,int(folds[g]),*scores[g].tolist()] for g in range(n)])
    print(f'H7 COMPLETE: {result["elapsed_seconds"]:.1f}s; output={out}',flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'participants/anabol/notebooks/configs/h7_trade_feature_window_dynamics.yaml')
    parser.add_argument('--resume-profiles',action='store_true',help='recover verified completed pass1 after loader failure')
    args=parser.parse_args()
    run(args.config,resume_profiles=args.resume_profiles)
