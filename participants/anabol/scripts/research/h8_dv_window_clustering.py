"""H8: W1-dv and H7 R/V clustering at batch and 100-row window scales."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, silhouette_score
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / 'notebooks/configs/h8_dv_window_clustering.yaml'
CFG = yaml.safe_load(CONFIG_PATH.read_text())
DATA = ROOT / CFG['data']['path']
OUT = ROOT / CFG['output']['directory']
FIELDS = [f'i{i}_dv{j}' for i in (0, 1) for j in range(4)]
SEED = CFG['experiment']['seed']
PILOT_N = CFG['pilot']['sequences']
PILOT_HELDOUT_N = CFG['pilot']['heldout_sequences']
WINDOW_ROWS = CFG['experiment']['window_rows']
K_VALUES = tuple(CFG['experiment']['k_values'])
WINDOW_GRID = CFG['w1']['window_quantile_grid']
BATCH_GRID = CFG['w1']['batch_quantile_grid']
WINDOW_TRAIN_SEQUENCES = CFG['fit']['window_train_sequences']
WINDOWS_PER_SEQUENCE = CFG['fit']['windows_per_train_sequence']
BATCH_TRAIN_MAX = CFG['pilot']['batch_train_max']
SCALE_FORMULA = CFG['scale']['formula']


def design_signature():
    spec = {
        'method_version': 'H8-W1-dv-H7-RV-v1', 'scale_formula': SCALE_FORMULA,
        'source_sha256': CFG['data']['expected_sha256'],
        'expected_row_groups': CFG['data']['expected_row_groups'],
        'rows_per_sequence': CFG['data']['expected_rows_per_sequence'],
        'shared_i0_i1_scales': CFG['scale']['shared_between_instruments'],
        'window_grid': WINDOW_GRID, 'batch_grid': BATCH_GRID,
        'window_rows': WINDOW_ROWS, 'k_values': K_VALUES,
        'seed': SEED,
        'pilot_selection': CFG['pilot']['selection'],
        'pilot_sequences': PILOT_N, 'pilot_heldout_sequences': PILOT_HELDOUT_N,
        'window_train_sequences': WINDOW_TRAIN_SEQUENCES,
        'windows_per_train_sequence': WINDOWS_PER_SEQUENCE,
        'batch_train_max_pilot': CFG['pilot']['batch_train_max'],
        'batch_train_max_full': CFG['fit']['batch_train_max'],
        'kmedoids_restarts': CFG['fit']['kmedoids_restarts'],
        'kmedoids_max_iterations': CFG['fit']['kmedoids_max_iterations'],
        'w1_assignment_agreement_min': CFG['w1']['assignment_agreement_min'],
        'w1_rank_correlation_min': CFG['w1']['rank_correlation_min'],
        'full_min_free_disk_gb': CFG['resources']['full_min_free_disk_gb'],
        'full_folds': 'row_group_index_mod_5_whole_sequence',
        'w1_metric': 'equal_mean_of_8_channel_midpoint_grid_L1_divided_by_train_H7_RMS',
        'rv_metric': 'H7_RV_four_coordinates_train_only_standard_scaling',
    }
    payload = json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(payload).hexdigest(), spec


def json_dump(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def runtime_versions():
    names = ('numpy', 'scipy', 'pandas', 'pyarrow', 'scikit-learn', 'PyYAML', 'matplotlib')
    return {name: importlib.metadata.version(name) for name in names}


def read_object(pf, group: int):
    cols = ['seq_ix', 'step_in_seq', 'need_prediction', *FIELDS]
    t = pf.read_row_group(group, columns=cols, use_threads=True)
    seq = t['seq_ix'].to_numpy(zero_copy_only=False)
    step = t['step_in_seq'].to_numpy(zero_copy_only=False)
    need = t['need_prediction'].to_numpy(zero_copy_only=False)
    assert t.num_rows == 20_000 and np.all(seq == seq[0])
    assert np.array_equal(step, np.arange(20_000, dtype=step.dtype))
    assert np.array_equal(need, step >= 99)
    x = np.column_stack([t[c].to_numpy(zero_copy_only=False) for c in FIELDS]).astype(np.float64)
    assert np.isfinite(x).all()
    return int(seq[0]), x


def rms_scales(pf, groups):
    # H7: one RMS scale per dv index, pooled equally over both instruments and sequences.
    ss = np.zeros((2, 4), dtype=np.float64)
    n_sequences = 0
    for g in groups:
        _, x = read_object(pf, int(g))
        d = np.diff(x, axis=0).reshape(-1, 2, 4)
        ss += np.mean(d * d, axis=0)
        n_sequences += 1
    pooled = np.sqrt(ss.sum(axis=0) / (2 * n_sequences))
    scales = np.tile(pooled, 2)
    assert np.isfinite(scales).all() and np.all(scales > 0), f'bad pooled H7 RMS increments: {scales}'
    assert np.array_equal(scales[:4], scales[4:])
    return scales


def quantile_profile(x, grid):
    """Inverse empirical CDF on a fixed midpoint grid; x is [rows, 8]."""
    q = (np.arange(grid) + 0.5) / grid
    return np.quantile(x, q, axis=0, method='linear').transpose(1, 0).astype(np.float32)


def rv_for_transitions(d, scales):
    """Return i0/i1 R, V, and descriptive V_active for one transition array."""
    blocks = d.reshape(-1, 2, 4)
    changed = np.any(blocks != 0, axis=2)
    z = blocks / scales.reshape(2, 4)
    l2 = np.sqrt(np.sum(z * z, axis=2))
    r = changed.mean(axis=0)
    v = l2.mean(axis=0)
    active = np.full(2, np.nan)
    np.divide(v, r, out=active, where=r > 0)
    assert np.allclose(v, r * np.nan_to_num(active), rtol=1e-12, atol=1e-12)
    assert np.all(v[r == 0] == 0)
    return np.column_stack([r, v, active])


def rv_for_window_deltas(d, scales):
    """Vectorized H7 R/V for nonoverlap windows; shape [window, transition, 8]."""
    blocks = d.reshape(d.shape[0], d.shape[1], 2, 4)
    changed = np.any(blocks != 0, axis=3)
    z = blocks / scales.reshape(1, 1, 2, 4)
    l2 = np.sqrt(np.sum(z * z, axis=3))
    r = changed.mean(axis=1)
    v = l2.mean(axis=1)
    active = np.full_like(v, np.nan)
    np.divide(v, r, out=active, where=r > 0)
    assert np.allclose(v, r * np.nan_to_num(active), rtol=1e-12, atol=1e-12)
    assert np.all(v[r == 0] == 0)
    return np.stack([r, v, active], axis=2)


def active_medians(values):
    return [float(np.median(values[np.isfinite(values[:, i]), i])) if np.isfinite(values[:, i]).any() else None
            for i in range(values.shape[1])]


def object_features(x, scales, win_grid=WINDOW_GRID, batch_grid=BATCH_GRID):
    """Raw-dv quantiles and H7 metrics. Windows exclude cross-window transitions."""
    nwin = len(x) // WINDOW_ROWS
    w = x[:nwin * WINDOW_ROWS].reshape(nwin, WINDOW_ROWS, 8)
    q = (np.arange(win_grid) + 0.5) / win_grid
    wp = np.quantile(w, q, axis=1, method='linear').transpose(1, 2, 0).astype(np.float32)
    bp = quantile_profile(x, batch_grid)
    w_d = np.diff(w, axis=1).reshape(nwin, WINDOW_ROWS - 1, 8)
    wf = rv_for_window_deltas(w_d, scales)
    bf = rv_for_transitions(np.diff(x, axis=0), scales)
    # Primary RV coordinates are R,V for each instrument; V_active is descriptive only.
    wf_core = wf[:, :, :2].reshape(nwin, 4).astype(np.float32)
    bf_core = bf[:, :2].reshape(4).astype(np.float32)
    wf_active = wf[:, :, 2].astype(np.float32)
    bf_active = bf[:, 2].astype(np.float32)
    return wp, bp, wf_core, bf_core, wf_active, bf_active


def transform_w1(profiles, scales):
    a = np.asarray(profiles, dtype=np.float64)
    return (a / scales[None, :, None]).reshape(len(a), -1)


def w1_distance_matrix(profiles, scales):
    x = transform_w1(profiles, scales)
    return squareform(pdist(x, metric='cityblock')) / x.shape[1]


def rv_transform_fit(x):
    mean = x.mean(axis=0)
    std = x.std(axis=0, ddof=0)
    assert np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std > 0), f'bad R/V train scales: {std}'
    return mean, std


def rv_distance_matrix(x, mean, std):
    z = (x - mean) / std
    return squareform(pdist(z, metric='euclidean'))


def kmedoids(D, k, seed, starts=3, max_iter=30):
    """PAM-style alternate updates on an already computed sample distance matrix."""
    n = D.shape[0]
    if k == 1:
        med = np.array([int(np.argmin(D.sum(axis=1)))])
        labels = np.zeros(n, dtype=np.int8)
        return med, labels, float(D[:, med[0]].sum())
    rng = np.random.default_rng(seed + k)
    best = None
    for _ in range(starts):
        med = rng.choice(n, k, replace=False)
        for _ in range(max_iter):
            labels = D[:, med].argmin(axis=1)
            nxt = med.copy()
            for c in range(k):
                ids = np.flatnonzero(labels == c)
                if len(ids):
                    nxt[c] = ids[np.argmin(D[np.ix_(ids, ids)].sum(axis=1))]
                else:
                    nxt[c] = int(np.argmax(D[:, med].min(axis=1)))
            if np.array_equal(nxt, med):
                break
            med = nxt
        labels = D[:, med].argmin(axis=1)
        if len(np.unique(med)) != k or len(np.unique(labels)) != k:
            continue
        loss = float(D[np.arange(n), med[labels]].sum())
        if best is None or loss < best[2]:
            best = (med.copy(), labels.copy(), loss)
    if best is None:
        raise AssertionError(f'could not fit {k} nonempty medoid clusters')
    return best


def sample_windows(seq_ids, rng, per_seq=WINDOWS_PER_SEQUENCE, max_seq=WINDOW_TRAIN_SEQUENCES):
    unique = np.unique(seq_ids)
    chosen_seq = rng.choice(unique, size=min(len(unique), max_seq), replace=False)
    pieces = []
    for sid in chosen_seq:
        rows = np.flatnonzero(seq_ids == sid)
        pieces.extend(rng.choice(rows, size=min(per_seq, len(rows)), replace=False).tolist())
    return np.asarray(pieces, dtype=np.int64)


def assign_w1(profiles, medoid_profiles, scales):
    q = transform_w1(profiles, scales)
    m = transform_w1(medoid_profiles, scales)
    d = cdist(q, m, metric='cityblock') / q.shape[1]
    return d.argmin(axis=1), d.min(axis=1)


def assign_w1_indices(profiles, object_ids, medoid_profiles, scales, chunk_size=25_000):
    """Chunked assignment keeps large heldout/full window transforms bounded."""
    n = len(object_ids)
    labels = np.empty(n, dtype=np.int8)
    distances = np.empty(n, dtype=np.float32)
    med = transform_w1(medoid_profiles, scales)
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        q = transform_w1(profiles[object_ids[start:stop]], scales)
        d = cdist(q, med, metric='cityblock') / q.shape[1]
        labels[start:stop] = d.argmin(axis=1)
        distances[start:stop] = d.min(axis=1)
    return labels, distances


def assign_rv(x, medoid_x, mean, std):
    q = (x - mean) / std
    m = (medoid_x - mean) / std
    d = cdist(q, m, metric='euclidean')
    return d.argmin(axis=1), d.min(axis=1)


def exact_w1(a, b):
    return np.mean(np.abs(np.sort(a, axis=0) - np.sort(b, axis=0)), axis=0)


def get_profiles(data, ids, scale, variant):
    if variant == 'w1':
        return data['profiles'][ids]
    return data['rv'][ids]


def build_pilot(pf, groups, train_groups, hold_groups, scales):
    by_group = {}
    for g in groups:
        sid, x = read_object(pf, int(g))
        wp, bp, wf, bf, wa, ba = object_features(x, scales)
        by_group[int(g)] = (sid, wp, bp, wf, bf, wa, ba, x.astype(np.float32))
    seq = np.concatenate([np.repeat(by_group[int(g)][0], 200) for g in groups])
    win_profiles = np.concatenate([by_group[int(g)][1] for g in groups])
    batch_profiles = np.stack([by_group[int(g)][2] for g in groups])
    win_rv = np.concatenate([by_group[int(g)][3] for g in groups])
    batch_rv = np.stack([by_group[int(g)][4] for g in groups])
    # Stable row order for all objects; seq IDs, not windows, determine fold membership.
    win_rows = np.tile(np.arange(200), len(groups))
    batch_seq = np.array([by_group[int(g)][0] for g in groups], dtype=np.int64)
    assert len(np.unique(batch_seq)) == len(groups), 'pilot row groups are not one-to-one with sequences'
    win_active = np.concatenate([by_group[int(g)][5] for g in groups])
    batch_active = np.stack([by_group[int(g)][6] for g in groups])
    return {'groups': np.asarray(groups), 'train_groups': np.asarray(train_groups), 'hold_groups': np.asarray(hold_groups),
            'batch_seq': batch_seq, 'window_seq': seq, 'window_index': win_rows,
            'batch_profiles': batch_profiles, 'window_profiles': win_profiles,
            'batch_rv': batch_rv, 'window_rv': win_rv,
            'batch_active': batch_active, 'window_active': win_active,
            'raw_by_group': {g: by_group[int(g)][7] for g in groups}}


def cluster_scope_all(data, train_mask, test_mask, seq_ids, variant, scales, seed, compute_silhouette=True):
    rng = np.random.default_rng(seed)
    p = data['profiles'] if variant == 'w1' else data['rv']
    train_ids_all = np.flatnonzero(train_mask)
    if data['unit'] == 'window':
        train_ids = train_ids_all[sample_windows(seq_ids[train_ids_all], rng)]
    else:
        train_ids = train_ids_all
        if len(train_ids) > BATCH_TRAIN_MAX:
            train_ids = rng.choice(train_ids, BATCH_TRAIN_MAX, replace=False)
    if variant == 'w1':
        D = w1_distance_matrix(p[train_ids], scales)
        metric = 'mean normalized per-channel raw-dv W1 on fixed quantile grid'
        train_transform = {'rms_increment_scales': scales.tolist()}
    else:
        mean, std = rv_transform_fit(p[train_ids])
        D = rv_distance_matrix(p[train_ids], mean, std)
        metric = 'Euclidean distance after train-only standard scaling of i0/i1 R,V'
        train_transform = {'mean': mean.tolist(), 'std': std.tolist()}
    test_ids = np.flatnonzero(test_mask)
    rng_sil = np.random.default_rng(seed + 91)
    if compute_silhouette and len(test_ids) > 1000:
        sil_pos = sample_windows(seq_ids[test_ids], rng_sil, per_seq=10, max_seq=100)
        sil_ids = test_ids[sil_pos]
    else:
        sil_pos = np.arange(len(test_ids))
        sil_ids = test_ids
    if compute_silhouette and len(sil_ids) > 4:
        if variant == 'w1':
            sil_distances = w1_distance_matrix(p[sil_ids], scales)
        else:
            sil_distances = rv_distance_matrix(p[sil_ids], mean, std)
    else:
        sil_distances = None
    out = {}
    for k in K_VALUES:
        med_local, _, loss = kmedoids(D, k, seed, starts=CFG['fit']['kmedoids_restarts'],
                                       max_iter=CFG['fit']['kmedoids_max_iterations'])
        med_ids = train_ids[med_local]
        if variant == 'w1':
            pred, dist = assign_w1_indices(p, test_ids, p[med_ids], scales)
        else:
            pred, dist = assign_rv(p[test_mask], p[med_ids], mean, std)
        silhouette = None
        if k > 1 and sil_distances is not None and len(np.unique(pred[sil_pos])) > 1:
            silhouette = float(silhouette_score(sil_distances, pred[sil_pos], metric='precomputed'))
        out[k] = {'train_ids': train_ids, 'med_ids': med_ids, 'pred': pred, 'dist': dist,
                  'metric': metric, 'transform': train_transform, 'train_loss': loss,
                  'heldout_mean_distance': float(np.mean(dist)),
                  'heldout_median_distance': float(np.median(dist)),
                  'heldout_silhouette': silhouette, 'med_profiles': p[med_ids],
                  'test_ids': test_ids, 'sil_ids': sil_ids}
    return out


def cluster_assignments(data, train_seq, hold_seq, scales, seed):
    results = {}
    for unit in ('batch', 'window'):
        if unit == 'batch':
            seq = data['batch_seq']; profiles = data['batch_profiles']; rv = data['batch_rv']
        else:
            seq = data['window_seq']; profiles = data['window_profiles']; rv = data['window_rv']
        sub = {'unit': unit, 'profiles': profiles, 'rv': rv}
        train_mask = np.isin(seq, train_seq)
        test_mask = np.isin(seq, hold_seq)
        assert train_mask.any() and test_mask.any() and not np.any(train_mask & test_mask)
        for variant in ('w1', 'rv'):
            fitted = cluster_scope_all(sub, train_mask, test_mask, seq, variant, scales, seed)
            for k, result in fitted.items():
                results[(unit, variant, k)] = result
    return results

def summaries(results, data, hold_seq):
    rows = []
    for (unit, variant, k), r in results.items():
        seq = data['batch_seq'] if unit == 'batch' else data['window_seq']
        test_seq = seq[r['test_ids']]
        labels = r['pred']
        unique = np.unique(labels)
        c = []
        for label in unique:
            mask = labels == label
            c.append({'cluster': int(label), 'n_objects': int(mask.sum()),
                      'prevalence': float(mask.mean()), 'n_sequences': int(np.unique(test_seq[mask]).size)})
        medoid_ids = r['med_ids']
        medoid_profiles = []
        for mid, profile in zip(medoid_ids, r['med_profiles']):
            item = {'seq_ix': int(seq[mid]), 'cluster_feature_profile': np.asarray(profile).tolist()}
            if unit == 'window':
                item['window_index'] = int(data['window_index'][mid])
            medoid_profiles.append(item)
        rows.append({'unit': unit, 'variant': variant, 'k': k,
                     'train_objects': int(len(r['train_ids'])), 'heldout_objects': int(len(labels)),
                     'heldout_sequences': int(len(hold_seq)),
                     'heldout_mean_distance': r['heldout_mean_distance'],
                     'heldout_median_distance': r['heldout_median_distance'],
                     'heldout_silhouette_sample': r['heldout_silhouette'],
                     'clusters': c, 'medoid_ids': r['med_ids'].tolist(),
                     'medoid_profiles': medoid_profiles,
                     'transform': r['transform'], 'metric': r['metric']})
    return rows


def bootstrap_stability(data, train_seq, anchor_seq, scales, seed):
    """Sequence subsampling on one fixed anchor set; report pairwise ARI, not p-values."""
    out = {}
    rng = np.random.default_rng(seed)
    n_resample = min(CFG['stability']['resampled_sequences'], len(train_seq))
    for unit in ('batch', 'window'):
        seq = data['batch_seq'] if unit == 'batch' else data['window_seq']
        sub = {'unit': unit, 'profiles': data[f'{unit}_profiles'], 'rv': data[f'{unit}_rv']}
        anchor_mask = np.isin(seq, anchor_seq)
        pred_by_model = {(variant, k): [] for variant in ('w1', 'rv') for k in (2, 3, 4)}
        for b in range(CFG['stability']['sequence_subsamples']):
            chosen = np.sort(rng.choice(train_seq, size=n_resample, replace=False))
            train_mask = np.isin(seq, chosen)
            assert not np.any(train_mask & anchor_mask)
            for variant in ('w1', 'rv'):
                fitted = cluster_scope_all(sub, train_mask, anchor_mask, seq, variant, scales,
                                           seed + 10_000 + b, compute_silhouette=False)
                for k in (2, 3, 4):
                    pred_by_model[(variant, k)].append(fitted[k]['pred'].astype(np.int16))
        for (variant, k), labels in pred_by_model.items():
            scores = [adjusted_rand_score(labels[i], labels[j])
                      for i in range(len(labels)) for j in range(i + 1, len(labels))]
            out[f'{unit}_{variant}_k{k}'] = {
                'n_sequence_subsamples': len(labels), 'n_common_anchor_objects': int(anchor_mask.sum()),
                'pairwise_ARI_median': float(np.median(scores)),
                'pairwise_ARI_q05': float(np.quantile(scores, .05)),
                'interpretation':'stability across whole-sequence subsamples on the same anchor objects; descriptive, not a significance test',
            }
    return out


def batch_window_comparison(results, data, hold_seq):
    rows = []
    for variant in ('w1', 'rv'):
        for k in (2, 3, 4):
            b = results[('batch', variant, k)]
            w = results[('window', variant, k)]
            bseq = data['batch_seq'][b['test_ids']]
            wseq = data['window_seq'][w['test_ids']]
            dominant = []; entropies = []
            for sid in hold_seq:
                labs = w['pred'][wseq == sid]
                counts = np.bincount(labs, minlength=k).astype(float)
                probs = counts / counts.sum()
                dominant.append(int(np.argmax(counts)))
                entropies.append(float(-np.sum(probs[probs > 0] * np.log(probs[probs > 0]))))
            batch_by_seq = dict(zip(bseq.tolist(), b['pred'].tolist()))
            batch_labels_ordered = [batch_by_seq[int(sid)] for sid in hold_seq]
            rows.append({'variant':variant,'k':k,
                'ARI_batch_label_vs_dominant_window_label':float(adjusted_rand_score(batch_labels_ordered, dominant)),
                'median_window_cluster_entropy_per_sequence':float(np.median(entropies)),
                'mean_window_cluster_entropy_per_sequence':float(np.mean(entropies)),
                'scope_note':'descriptive scale comparison only; batch labels do not imply within-sequence homogeneity'})
    return rows


def exact_w1_audit(pf, data, results, hold_groups, scales, seed):
    """Compare grid distances/assignments to exact sorted-sample W1 on heldout anchors."""
    rng = np.random.default_rng(seed)
    hgroups = np.asarray(hold_groups)
    chosen_groups = rng.choice(hgroups, size=min(10, len(hgroups)), replace=False)
    exact_windows = []; exact_batches = []; exact_w_sequences = []; exact_w_rows = []
    for g in chosen_groups:
        sid, x = read_object(pf, int(g))
        w = x[:20_000].reshape(200, 100, 8)
        # two windows per selected sequence, evenly spaced and preregistered by seed
        ids = rng.choice(200, 2, replace=False)
        exact_windows.extend(w[ids]); exact_w_sequences.extend([sid] * 2); exact_w_rows.extend(ids.tolist())
        exact_batches.append(x)
    audit = {}
    for unit, raw in [('window', np.asarray(exact_windows)), ('batch', np.asarray(exact_batches))]:
        profiles = data['window_profiles'] if unit == 'window' else data['batch_profiles']
        seq = data['window_seq'] if unit == 'window' else data['batch_seq']
        anchors_seq = np.asarray(exact_w_sequences if unit == 'window' else [read_object(pf,int(g))[0] for g in chosen_groups])
        anchor_indices = []
        for sid, row in zip(anchors_seq, exact_w_rows if unit == 'window' else [None]*len(anchors_seq)):
            if unit == 'window': anchor_indices.append(np.flatnonzero((seq == sid) & (data['window_index'] == row))[0])
            else: anchor_indices.append(np.flatnonzero(seq == sid)[0])
        exact_grid_profiles = np.stack([quantile_profile(a, WINDOW_GRID if unit=='window' else BATCH_GRID) for a in raw])
        exact_ids = np.asarray(anchor_indices)
        for variant in ('w1',):
            for k in (2, 3, 4):
                r = results[(unit, variant, k)]
                med_ids = r['med_ids']
                med_profiles = profiles[med_ids]
                # Retrieve raw empirical arrays for medoids from their source sequence/window.
                med_raw = []
                group_lookup = data['seq_to_group']
                for mid in med_ids:
                    sid = int(seq[mid])
                    assert sid in group_lookup, f'medoid seq_ix {sid} is outside the pilot sample'
                    _, mx = read_object(pf, group_lookup[sid])
                    if unit == 'window':
                        wi = int(data['window_index'][mid]); med_raw.append(mx[wi*100:(wi+1)*100])
                    else:
                        med_raw.append(mx)
                med_raw = np.asarray(med_raw)
                grid_matrix = (np.abs(exact_grid_profiles[:,None,:,:] - med_profiles[None,:,:,:])
                               / scales[None, None, :, None]).mean(axis=(2,3))
                exact_matrix = np.empty((len(raw), len(med_raw)), dtype=np.float64)
                for i, obs in enumerate(raw):
                    for j, med in enumerate(med_raw):
                        exact_matrix[i,j] = np.mean(exact_w1(obs, med) / scales.reshape(2,4).reshape(8))
                grid_labels = grid_matrix.argmin(axis=1); exact_labels = exact_matrix.argmin(axis=1)
                all_grid = grid_matrix.ravel(); all_exact = exact_matrix.ravel()
                rho = float(spearmanr(all_grid, all_exact).statistic)
                if not np.isfinite(rho):
                    rho = 0.0
                audit[f'{unit}_k{k}'] = {'n_objects': len(raw), 'n_medoid_comparisons': int(all_exact.size),
                    'spearman_grid_vs_exact': rho,
                    'nearest_medoid_agreement': float(np.mean(grid_labels == exact_labels)),
                    'grid_distance_mae': float(np.mean(np.abs(all_grid-all_exact))),
                    'grid_distance_q95_abs_error': float(np.quantile(np.abs(all_grid-all_exact), .95))}
    return audit


def full_fold_scales(pf):
    n = pf.num_row_groups; nf = 5
    sum_by_fold = np.zeros((nf, 2, 4), dtype=np.float64)
    for g in range(n):
        _, x = read_object(pf, g)
        d = np.diff(x, axis=0).reshape(-1, 2, 4)
        sum_by_fold[g % nf] += np.mean(d * d, axis=0)
        if (g + 1) % 1000 == 0 or g + 1 == n:
            print(f'full scale scan {g+1}/{n}', flush=True)
    total = sum_by_fold.sum(axis=0)
    n_per_fold = np.bincount(np.arange(n) % nf, minlength=nf)
    by_fold = []
    for f in range(nf):
        pooled = np.sqrt((total - sum_by_fold[f]).sum(axis=0) / (2 * (n - n_per_fold[f])))
        s = np.tile(pooled, 2)
        assert np.isfinite(s).all() and np.all(s > 0) and np.array_equal(s[:4], s[4:])
        by_fold.append(s)
    full_pooled = np.sqrt(total.sum(axis=0) / (2 * n))
    full = np.tile(full_pooled, 2)
    assert np.isfinite(full).all() and np.all(full > 0) and np.array_equal(full[:4], full[4:])
    return np.asarray(by_fold), full


def build_full_features(pf, scales_by_fold, full_scales):
    n = pf.num_row_groups; nwin = 20_000 // WINDOW_ROWS; nw = n * nwin
    folder = OUT / 'full_features'; folder.mkdir(parents=True, exist_ok=True)
    specs = {
        'window_profiles': ((nw, 8, WINDOW_GRID), np.float32),
        'batch_profiles': ((n, 8, BATCH_GRID), np.float32),
        'window_rv_by_scale': ((6, nw, 4), np.float32), 'batch_rv_by_scale': ((6, n, 4), np.float32),
        'window_active_by_scale': ((6, nw, 2), np.float32), 'batch_active_by_scale': ((6, n, 2), np.float32),
        'batch_seq': ((n,), np.int32), 'batch_fold': ((n,), np.int8),
    }
    arrays = {k: np.lib.format.open_memmap(folder / f'{k}.npy', mode='w+', dtype=dt, shape=shape)
              for k, (shape, dt) in specs.items()}
    arrays['window_seq'] = np.lib.format.open_memmap(folder / 'window_seq.npy', mode='w+', dtype=np.int32, shape=(nw,))
    arrays['window_fold'] = np.lib.format.open_memmap(folder / 'window_fold.npy', mode='w+', dtype=np.int8, shape=(nw,))
    arrays['window_index'] = np.lib.format.open_memmap(folder / 'window_index.npy', mode='w+', dtype=np.uint8, shape=(nw,))
    scale_sets = np.vstack([scales_by_fold, full_scales[None, :]])
    for g in range(n):
        sid, x = read_object(pf, g)
        fold = g % 5
        windows = x.reshape(nwin, WINDOW_ROWS, 8)
        q = (np.arange(WINDOW_GRID) + .5) / WINDOW_GRID
        wp = np.quantile(windows, q, axis=1, method='linear').transpose(1, 2, 0).astype(np.float32)
        bp = quantile_profile(x, BATCH_GRID)
        dwin = np.diff(windows, axis=1)
        dbatch = np.diff(x, axis=0)
        sl = slice(g*nwin, (g+1)*nwin)
        arrays['window_profiles'][sl] = wp
        arrays['batch_profiles'][g] = bp
        for sidx, scale in enumerate(scale_sets):
            wmetric = rv_for_window_deltas(dwin, scale)
            bmetric = rv_for_transitions(dbatch, scale)
            arrays['window_rv_by_scale'][sidx, sl] = wmetric[:, :, :2].reshape(nwin, 4)
            arrays['batch_rv_by_scale'][sidx, g] = bmetric[:, :2].reshape(4)
            arrays['window_active_by_scale'][sidx, sl] = wmetric[:, :, 2]
            arrays['batch_active_by_scale'][sidx, g] = bmetric[:, 2]
        arrays['batch_seq'][g] = sid
        arrays['batch_fold'][g] = fold
        arrays['window_seq'][sl] = sid
        arrays['window_fold'][sl] = fold
        arrays['window_index'][sl] = np.arange(nwin, dtype=np.uint8)
        if (g + 1) % 500 == 0 or g + 1 == n:
            print(f'full feature scan {g+1}/{n}', flush=True)
    for a in arrays.values(): a.flush()
    result = {k: np.load(folder / f'{k}.npy', mmap_mode='r') for k in arrays}
    return result


def _write_csv(path, rows):
    if not rows: return
    import csv
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def full_scope_dict(data, unit, scale_index):
    return {'unit':unit, 'profiles':data[f'{unit}_profiles'],
            'rv':data[f'{unit}_rv_by_scale'][scale_index]}


def full_composition(labels, batch_seq, window_seq, variant, k):
    b = labels[('batch', variant, k)]
    w = labels[('window', variant, k)]
    seq_ids = np.asarray(batch_seq)
    rows = []
    for idx, sid in enumerate(seq_ids):
        labs = w[idx*200:(idx+1)*200]
        counts = np.bincount(labs, minlength=k).astype(float)
        p = counts / counts.sum()
        rows.append({'seq_ix':int(sid), 'batch_cluster':int(b[idx]),
                     'dominant_window_cluster':int(np.argmax(counts)),
                     'window_cluster_entropy':float(-np.sum(p[p>0]*np.log(p[p>0]))),
                     'dominant_window_prevalence':float(p.max()),
                     'window_cluster_proportions':p.tolist()})
    return rows


def plot_full_results(data, labels, fullfit, compositions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir = OUT / 'figures'; figdir.mkdir(parents=True, exist_ok=True)
    qwin = (np.arange(WINDOW_GRID) + .5) / WINDOW_GRID
    qbatch = (np.arange(BATCH_GRID) + .5) / BATCH_GRID
    names = FIELDS
    for unit, grid in (('batch',qbatch),('window',qwin)):
        prof = fullfit[(unit,'w1',3)]['med_profiles']
        fig, axes = plt.subplots(2,4,figsize=(14,7),sharex=True)
        for c,ax in enumerate(axes.flat):
            for j in range(3): ax.plot(grid, prof[j,c], label=f'cluster {j}')
            ax.set_title(names[c]); ax.grid(alpha=.2)
        axes[-1,0].set_xlabel('Raw-dv quantile')
        axes[0,0].legend(frameon=False)
        fig.suptitle(f'W1 medoid raw-dv profiles, {unit}, k=3')
        fig.tight_layout(); fig.savefig(figdir/f'w1_medoids_{unit}.png',dpi=150); plt.close(fig)
        feats = data[f'{unit}_rv']
        lab = labels[(unit,'rv',3)]
        ids = np.arange(len(lab))
        if len(ids) > 20_000: ids = np.random.default_rng(SEED).choice(ids,20_000,replace=False)
        fig, axes = plt.subplots(1,2,figsize=(11,4))
        for i,ax in enumerate(axes):
            ax.scatter(feats[ids,2*i],feats[ids,2*i+1],c=lab[ids],s=4,alpha=.2,cmap='tab10')
            centers = fullfit[(unit,'rv',3)]['med_profiles']
            ax.scatter(centers[:,2*i],centers[:,2*i+1],marker='X',s=90,c=np.arange(3),cmap='tab10',edgecolor='black')
            ax.set_xlabel(f'i{i}_R'); ax.set_ylabel(f'i{i}_V'); ax.grid(alpha=.2)
        fig.suptitle(f'H7 R/V clusters, {unit}, k=3')
        fig.tight_layout(); fig.savefig(figdir/f'rv_clusters_{unit}.png',dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    for ax,variant in zip(axes,('w1','rv')):
        rows = compositions[(variant,3)]
        x = [r['dominant_window_prevalence'] for r in rows]
        y = [r['window_cluster_entropy'] for r in rows]
        c = [r['batch_cluster'] for r in rows]
        ax.scatter(x,y,c=c,cmap='tab10',s=10,alpha=.6)
        ax.set_title(f'{variant.upper()} k=3'); ax.set_xlabel('Dominant window-cluster share'); ax.set_ylabel('Window-label entropy')
        ax.grid(alpha=.2)
    fig.suptitle('Batch label vs within-sequence window mixture (descriptive)')
    fig.tight_layout(); fig.savefig(figdir/'batch_window_mixture.png',dpi=150); plt.close(fig)


def run_full():
    global OUT
    pilot_path = OUT / 'pilot_summary.json'
    pilot = json.loads(pilot_path.read_text())
    signature, spec = design_signature()
    assert pilot['pilot_gate_passed'], 'full stage blocked because pilot gate failed'
    assert pilot['source_sha256_before'] == CFG['data']['expected_sha256']
    assert pilot['config_sha256'] == file_sha256(CONFIG_PATH), 'config changed after pilot'
    assert pilot['pilot_script_sha256'] == file_sha256(Path(__file__)), 'runner changed after pilot; rerun pilot before full stage'
    assert pilot['design_signature'] == signature, 'pilot approval is stale for the current design/config'
    assert pilot['design_spec']['scale_formula'] == SCALE_FORMULA
    assert pilot['design_spec']['window_grid'] == WINDOW_GRID
    assert pilot['design_spec']['batch_grid'] == BATCH_GRID
    assert pilot['pilot']['window_grid'] == WINDOW_GRID and pilot['pilot']['batch_grid'] == BATCH_GRID
    assert pilot['rms_increment_scales_train_only']['formula'] == SCALE_FORMULA
    full_out = OUT / 'full_train'
    if full_out.exists():
        raise FileExistsError(f'refusing to overwrite existing full output: {full_out}')
    n = CFG['data']['expected_row_groups']; nw = n * (CFG['data']['expected_rows_per_sequence'] // WINDOW_ROWS)
    estimated_bytes = (nw * 8 * WINDOW_GRID * 4 + n * 8 * BATCH_GRID * 4
        + 6 * nw * 4 * 4 + 6 * n * 4 * 4 + 6 * nw * 2 * 4 + 6 * n * 2 * 4
        + n * 4 + nw * 6)
    required_bytes = max(int(CFG['resources']['full_min_free_disk_gb'] * 1024**3), int(estimated_bytes * 1.5))
    available_bytes = shutil.disk_usage(OUT).free
    assert available_bytes >= required_bytes, f'insufficient disk: available={available_bytes}, required={required_bytes}'
    print(f'full output disk check: estimated={estimated_bytes} bytes, available={available_bytes} bytes', flush=True)
    full_out.mkdir(parents=True)
    marker = full_out / '.running'
    marker.write_text('H8 full TRAIN run started; presence means incomplete.\n')
    OUT = full_out
    source_hash_before = file_sha256(DATA)
    assert source_hash_before == CFG['data']['expected_sha256']
    pf = pq.ParquetFile(DATA)
    n = pf.num_row_groups
    assert n == CFG['data']['expected_row_groups']
    scales_by_fold, full_scales = full_fold_scales(pf)
    np.save(OUT/'full_rms_scales_by_fold.npy', scales_by_fold)
    data = build_full_features(pf, scales_by_fold, full_scales)
    seq = data['batch_seq']; fold = data['batch_fold']
    assert len(np.unique(seq)) == n and np.isfinite(data['batch_rv_by_scale']).all()
    assert np.isfinite(data['window_rv_by_scale']).all()
    assert np.array_equal(data['window_seq'], np.repeat(seq,200))
    assert np.array_equal(data['window_fold'], np.repeat(fold,200))
    assert np.any(data['window_rv_by_scale'][0,:,0] == 0), 'all-zero update windows must remain in the data'
    global BATCH_TRAIN_MAX
    BATCH_TRAIN_MAX = CFG['fit']['batch_train_max']
    cv_metrics=[]; cv_labels={}; fullfit={}; full_labels={}; profile_rows=[]
    for unit in ('batch','window'):
        size = n if unit=='batch' else n*200
        for variant in ('w1','rv'):
            for k in K_VALUES:
                arr=np.full(size,255,dtype=np.uint8)
                cv_labels[(unit,variant,k)]=arr
        for f in range(5):
            train_mask=fold!=f if unit=='batch' else data['window_fold']!=f
            test_mask=fold==f if unit=='batch' else data['window_fold']==f
            ids_seq=seq if unit=='batch' else data['window_seq']
            train_seq=np.unique(ids_seq[train_mask]); hold_seq=np.unique(ids_seq[test_mask])
            assert not np.intersect1d(train_seq,hold_seq).size
            scales=scales_by_fold[f]
            data['batch_rv'] = data['batch_rv_by_scale'][f]
            data['window_rv'] = data['window_rv_by_scale'][f]
            sub=full_scope_dict(data,unit,f)
            for variant in ('w1','rv'):
                fitted=cluster_scope_all(sub,train_mask,test_mask,ids_seq,variant,scales,SEED+f*100+len(cv_metrics))
                for k,r in fitted.items():
                    cv_labels[(unit,variant,k)][r['test_ids']]=r['pred'].astype(np.uint8)
                    counts=[]
                    for cl in range(k):
                        mask=r['pred']==cl
                        counts.append({'cluster':cl,'n_objects':int(mask.sum()),'n_sequences':int(np.unique(ids_seq[r['test_ids']][mask]).size)})
                    cv_metrics.append({'fold':f,'unit':unit,'variant':variant,'k':k,
                        'train_sequences':len(train_seq),'heldout_sequences':len(hold_seq),
                        'train_objects_for_medoids':len(r['train_ids']),'heldout_objects':len(r['pred']),
                        'heldout_mean_distance':r['heldout_mean_distance'],
                        'heldout_median_distance':r['heldout_median_distance'],
                        'heldout_silhouette_sample':r['heldout_silhouette'],
                        'clusters':json.dumps(counts,separators=(',',':')),
                        'medoid_seq_ix':json.dumps(np.asarray(ids_seq)[r['med_ids']].astype(int).tolist()),
                        'scaler':json.dumps(r['transform'],separators=(',',':'))})
                    del r
                print(f'CV fold={f} unit={unit} variant={variant} done',flush=True)
    # Every object must receive one grouped out-of-sequence assignment.
    for key, arr in cv_labels.items(): assert np.all(arr != 255), f'missing OOS labels: {key}'
    _write_csv(OUT/'heldout_metrics.csv',cv_metrics)
    for unit in ('batch','window'):
        size=n if unit=='batch' else n*200
        seq_ids=seq if unit=='batch' else data['window_seq']
        all_train=np.ones(size,dtype=bool); all_test=np.ones(size,dtype=bool)
        data['batch_rv'] = data['batch_rv_by_scale'][5]
        data['window_rv'] = data['window_rv_by_scale'][5]
        sub=full_scope_dict(data,unit,5)
        for variant in ('w1','rv'):
            fitted=cluster_scope_all(sub,all_train,all_test,seq_ids,variant,full_scales,SEED+9000)
            for k,r in fitted.items():
                labels=r['pred'].astype(np.uint8)
                full_labels[(unit,variant,k)]=labels
                fullfit[(unit,variant,k)]={'med_profiles':r['med_profiles'], 'med_ids':r['med_ids']}
                # Final fit profile table; W1 profiles retain raw-dv quantiles, R/V stay interpretable.
                for j,mid in enumerate(r['med_ids']):
                    if variant=='w1':
                        for ch,name in enumerate(FIELDS):
                            for qi,val in enumerate(r['med_profiles'][j,ch]):
                                profile_rows.append({'unit':unit,'variant':variant,'k':k,'cluster':j,
                                    'medoid_seq_ix':int(seq_ids[mid]),'window_index':int(data['window_index'][mid]) if unit=='window' else None,
                                    'channel':name,'quantile_grid_index':qi,'quantile_probability':float(((qi+.5)/(WINDOW_GRID if unit=='window' else BATCH_GRID))),
                                    'value':float(val),'feature':'raw_dv'})
                    else:
                        for fi,name in enumerate(('i0_R','i0_V','i1_R','i1_V')):
                            profile_rows.append({'unit':unit,'variant':variant,'k':k,'cluster':j,
                                'medoid_seq_ix':int(seq_ids[mid]),'window_index':int(data['window_index'][mid]) if unit=='window' else None,
                                'channel':name,'quantile_grid_index':None,'quantile_probability':None,
                                'value':float(r['med_profiles'][j,fi]),'feature':'R_V'})
    # Stability: sequence subsamples predict the same 100 anchors, excluded from prototype fitting.
    anchor_rng=np.random.default_rng(SEED+404)
    anchor_seq=np.sort(anchor_rng.choice(np.unique(seq[fold==0]),size=CFG['stability']['anchor_sequences'],replace=False))
    stability_train_seq=np.unique(seq[fold!=0])
    data['batch_rv'] = data['batch_rv_by_scale'][0]
    data['window_rv'] = data['window_rv_by_scale'][0]
    stability=bootstrap_stability(data,stability_train_seq,anchor_seq,scales_by_fold[0],SEED+5000)
    compositions={}
    for variant in ('w1','rv'):
        for k in (2,3,4): compositions[(variant,k)]=full_composition(full_labels,seq,data['window_seq'],variant,k)
    # Save compact out-of-sequence and full-fit labels plus sequence fold manifests.
    np.savez_compressed(OUT/'cv_labels.npz', **{f'{u}_{v}_k{k}':a for (u,v,k),a in cv_labels.items()})
    np.savez_compressed(OUT/'full_fit_labels.npz', **{f'{u}_{v}_k{k}':a for (u,v,k),a in full_labels.items()})
    split_rows=[{'row_group_index':g,'seq_ix':int(seq[g]),'fold':int(fold[g]),'fold_role':'heldout_in_fold'} for g in range(n)]
    _write_csv(OUT/'sequence_folds.csv',split_rows)
    _write_csv(OUT/'cluster_profiles.csv',profile_rows)
    for (variant,k),rows in compositions.items():
        _write_csv(OUT/f'window_composition_{variant}_k{k}.csv',rows)
    data['batch_rv'] = data['batch_rv_by_scale'][5]
    data['window_rv'] = data['window_rv_by_scale'][5]
    plot_full_results(data,full_labels,fullfit,compositions)
    source_hash_after=file_sha256(DATA)
    assert source_hash_after==source_hash_before, 'source changed during full run'
    full_cluster_sizes=[]
    for (unit,variant,k),lab in full_labels.items():
        ids_seq=seq if unit=='batch' else data['window_seq']
        for cl in range(k):
            mask=lab==cl
            full_cluster_sizes.append({'unit':unit,'variant':variant,'k':k,'cluster':cl,
                'n_objects':int(mask.sum()),'prevalence':float(mask.mean()),
                'n_sequences':int(np.unique(ids_seq[mask]).size)})
    active_summary={}
    for unit in ('batch','window'):
        rv=data[f'{unit}_rv_by_scale'][5].reshape(-1,2,2)
        active=data[f'{unit}_active_by_scale'][5]
        active_summary[unit]={'zero_activity_units_by_instrument':(rv[:,:,0]==0).sum(axis=0).astype(int).tolist(),
            'V_active_n_defined':[int(np.isfinite(active[:,i]).sum()) for i in range(2)],
            'V_active_median_when_defined':active_medians(active)}
    summary={'status':'full_train_complete','source':str(DATA),'source_sha256_before':source_hash_before,
        'source_sha256_after':source_hash_after,'source_size_bytes':DATA.stat().st_size,
        'data':{'sequences':n,'rows_per_sequence':20000,'windows_per_sequence':200,'total_windows':n*200,
                'window_rows':100,'internal_differences':99,'need_prediction_mask_checked':True,
                'targets_read':False,'valid_read':False,'is_scored_used':False},
        'disk_budget':{'estimated_feature_bytes':estimated_bytes,'required_free_bytes':required_bytes,
                       'available_before_run_bytes':available_bytes},
        'folds':{'assignment':'row_group_index % 5; one full sequence per row group; shuffled storage split, not chronological',
                 'sizes_sequences':np.bincount(fold,minlength=5).tolist(),
                 'scales_by_heldout_fold':scales_by_fold.tolist(),
                 'scale_formula_id':SCALE_FORMULA,
                 'scale_equation':'s_j^2 = (1/(2*|train sequences|)) * sum_g sum_i mean_t[(delta dv[g,t,i,j])^2]',
                 'full_fit_scales':{'pooled_by_dv_index':full_scales[:4].tolist(),'tiled':full_scales.tolist()},
                 'window_medoids':'50 windows from each of 100 training sequences; same sequence fold split',
                 'batch_medoids':'up to 1000 whole training sequences'},
        'w1':{'metric':'mean over 8 channels and fixed quantile-grid coordinates of absolute quantile difference divided by pooled H7 RMS increment scale',
              'window_grid':WINDOW_GRID,'batch_grid':BATCH_GRID,'order_and_joint_dependence':'ignored by marginal W1'},
        'rv':{'coordinates':['i0_R','i0_V','i1_R','i1_V'],'V_definition':'mean standardized block L2 update including zeros',
              'V_active':'descriptive only; undefined when R=0; not used for clustering'},
        'validation_metrics_rows':len(cv_metrics),'heldout_metrics':cv_metrics,
        'full_fit_cluster_sizes':full_cluster_sizes,'V_active_descriptive_only':active_summary,
        'stability_common_anchor':{'anchor_seq_ix':anchor_seq.tolist(),'train_sequence_pool_excludes_anchor':True,'results':stability},
        'batch_window_comparison':'window cluster proportions/entropy compared descriptively with one batch label; cannot prove sequence homogeneity',
        'runtime':{'python':__import__('sys').version.split()[0],'packages':runtime_versions(),
                   'environment':'/opt/anaconda3/bin/python; uv unavailable; no dependencies installed',
                   'project_constraint_note':'pandas 2.1.4 and pyarrow 16.1.0 match recorded H7 runtime but are below current root pyproject minimums'},
        'pilot_w1_grid_audit':pilot['pilot']['w1_audit'],
        'cv_label_metadata':{'path':'cv_labels.npz','meaning':'cluster IDs are fold-local, generated by different fold medoids; do not pool as aligned categories',
            'full_fit_labels_path':'full_fit_labels.npz','full_fit_labels_meaning':'separate descriptive all-TRAIN fit, not cross-validated labels'}}
    json_dump(OUT/'full_summary.json',summary)
    marker.unlink()
    print(f'FULL TRAIN complete: {n} sequences, {n*200} windows',flush=True)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['pilot', 'full'], default='pilot')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == 'full':
        run_full()
        return
    source_hash_before = file_sha256(DATA)
    assert source_hash_before == CFG['data']['expected_sha256'], f'source hash mismatch: {source_hash_before}'
    pf = pq.ParquetFile(DATA)
    assert pf.num_row_groups == CFG['data']['expected_row_groups']
    assert pf.metadata.num_rows == CFG['data']['expected_row_groups'] * CFG['data']['expected_rows_per_sequence']
    # Deterministic evenly spaced storage groups; 100 are reserved as sequence-level holdout.
    groups = np.linspace(0, pf.num_row_groups - 1, PILOT_N, dtype=int)
    rng = np.random.default_rng(SEED)
    hold_groups = np.sort(rng.choice(groups, PILOT_HELDOUT_N, replace=False))
    train_groups = np.setdiff1d(groups, hold_groups)
    assert len(train_groups) == 400 and len(hold_groups) == 100
    assert len(np.unique(groups)) == PILOT_N and not np.intersect1d(train_groups, hold_groups).size
    pilot_train_mask = np.isin(groups, train_groups)
    pilot_hold_mask = np.isin(groups, hold_groups)
    assert np.all(pilot_train_mask ^ pilot_hold_mask)
    t0 = time.time()
    scales = rms_scales(pf, train_groups)
    data = build_pilot(pf, groups, train_groups, hold_groups, scales)
    data['seq_to_group'] = {int(data['batch_seq'][i]): int(groups[i]) for i in range(len(groups))}
    train_seq = data['batch_seq'][pilot_train_mask]
    hold_seq = data['batch_seq'][pilot_hold_mask]
    assert len(train_seq) == len(train_groups) and len(hold_seq) == len(hold_groups)
    assert not np.intersect1d(train_seq, hold_seq).size
    # Shape-neutral W1 analysis uses raw dv profiles; scales only normalize cross-channel distance.
    # RV has four train-scaled coordinates: i0_R, i0_V, i1_R, i1_V.
    results = cluster_assignments(data, train_seq, hold_seq, scales, SEED)
    for (unit, variant, k), result in results.items():
        seq = data['batch_seq'] if unit == 'batch' else data['window_seq']
        assert np.all(np.isin(seq[result['med_ids']], train_seq)), f'heldout sequence leaked into {unit}/{variant}/k{k} medoids'
    rows = summaries(results, data, hold_seq)
    stability = bootstrap_stability(data, train_seq, hold_seq, scales, SEED + 5000)
    scale_comparison = batch_window_comparison(results, data, hold_seq)
    # Required accounting assertions: full-batch and 200 windows/object, all-zero windows retained.
    assert data['window_profiles'].shape == (PILOT_N*(20_000//WINDOW_ROWS), 8, WINDOW_GRID)
    assert data['batch_profiles'].shape == (PILOT_N, 8, BATCH_GRID)
    assert np.all(data['batch_rv'] >= 0) and np.all(data['window_rv'] >= 0)
    assert np.isfinite(data['batch_rv']).all() and np.isfinite(data['window_rv']).all()
    assert np.any(data['window_rv'][:,0] == 0), 'pilot did not retain any R=0 windows'
    audit = exact_w1_audit(pf, data, results, hold_groups, scales, SEED+777)
    audit_ok = all(x['nearest_medoid_agreement'] >= CFG['w1']['assignment_agreement_min']
                   and x['spearman_grid_vs_exact'] >= CFG['w1']['rank_correlation_min'] for x in audit.values())
    active_summary = {}
    for unit in ('batch', 'window'):
        r = data[f'{unit}_rv'].reshape(-1, 2, 2)
        a = data[f'{unit}_active']
        active_summary[unit] = {
            'zero_activity_units_by_instrument': (r[:, :, 0] == 0).sum(axis=0).astype(int).tolist(),
            'V_active_median_when_defined': active_medians(a),
            'V_active_n_defined': [int(np.isfinite(a[:, i]).sum()) for i in range(2)],
        }
    signature, design_spec = design_signature()
    source_hash_after = file_sha256(DATA)
    assert source_hash_after == source_hash_before, 'source changed during pilot'
    report = {'status':'pilot_complete', 'source':str(DATA), 'source_size_bytes':DATA.stat().st_size,
        'source_sha256_before':source_hash_before, 'source_sha256_after':source_hash_after,
        'design_signature':signature,'design_spec':design_spec,
        'config_sha256':file_sha256(CONFIG_PATH),'pilot_script_sha256':file_sha256(Path(__file__)),
        'pilot': {'selected_row_groups':groups.tolist(),'train_row_groups':train_groups.tolist(),'heldout_row_groups':hold_groups.tolist(),
                  'train_sequences':len(train_groups),'heldout_sequences':len(hold_groups),'seed':SEED,
                  'train_seq_ix':[int(data['batch_seq'][i]) for i in np.flatnonzero(np.isin(groups, train_groups))],
                  'heldout_seq_ix':[int(data['batch_seq'][i]) for i in np.flatnonzero(np.isin(groups, hold_groups))],
                  'window_rows':100,'windows_per_sequence':200,'window_grid':WINDOW_GRID,'batch_grid':BATCH_GRID,
                  'w1_assignment_gates':{'nearest_medoid_agreement_min':CFG['w1']['assignment_agreement_min'],
                                         'spearman_min':CFG['w1']['rank_correlation_min']},
                  'w1_audit':audit,'w1_grid_gate_passed':bool(audit_ok),
                  'batch_train_object_limit':CFG['pilot']['batch_train_max'],
                  'window_medoid_sample':'50 windows from each of 100 training sequences'},
        'rms_increment_scales_train_only':{
            'formula':SCALE_FORMULA,
            'equation':'s_j^2 = (1/(2*|train sequences|)) * sum_g sum_i mean_t[(delta dv[g,t,i,j])^2]',
            'h7_pooled_by_dv_index':scales[:4].tolist(),
            'tiled_i0_i1_effective':scales.tolist(),
        }, 'clusters':rows,
        'stability_on_common_sequence_holdout':stability,
        'batch_vs_window_descriptive_comparison':scale_comparison,
        'V_active_descriptive_only':active_summary,
        'sequence_grouping':{'pilot':'100 whole sequences held out; no window-level split','full':'not run in pilot'},
        'full_stage_plan': {
            'fold_assignment':'row_group_index modulo 5; each row group is asserted to contain one complete seq_ix; storage-fold validation, not chronology',
            'scales':'recompute per fold from the four training folds only; precompute R/V arrays under each fold scale for every train and heldout object; full-fit uses full-TRAIN scales',
            'models':'for W1-dv and R/V, fit k=1,2,3,4 at batch and window scales; train window medoids on a sequence-balanced sample, assign heldout sequences to frozen medoids',
            'w1_assignment':'chunked in 25,000-object blocks; no all-window pairwise matrix or all-window float64 transform',
            'stability':'10 whole-sequence subsamples per final model, using a common 100-sequence anchor set',
            'artifacts':['full_train/full_summary.json','full_train/heldout_metrics.csv','full_train/cv_labels.npz','full_train/full_fit_labels.npz','full_train/cluster_profiles.csv','full_train/figures/'],
            'batch_window_comparison':'summarize window-label prevalence and entropy by sequence, compare descriptively with one batch label; no homogeneity inference',
        },
        'run_seconds':time.time()-t0,'pilot_gate_passed':bool(audit_ok),
        'runtime':{'python':__import__('sys').version.split()[0],'packages':runtime_versions(),
                   'environment':'/opt/anaconda3/bin/python; uv unavailable; no dependencies installed',
                   'project_constraint_note':'pandas 2.1.4 and pyarrow 16.1.0 match recorded H7 runtime but are below current root pyproject minimums'},
        'quantile_grid_training_note':'The midpoint grid is a fixed analytic evaluation grid, not estimated from either train or heldout sequences.'}
    json_dump(OUT/'pilot_summary.json', report)
    print(json.dumps({'pilot_gate_passed':audit_ok,'audit':audit,'run_seconds':report['run_seconds']},indent=2))
    if not audit_ok:
        raise SystemExit('PILOT GATE FAILED: stop; report and request design decision before any method change/full run')

if __name__ == '__main__':
    main()
