"""H11 reciprocal half-split W1 clustering using H7/H8 caches."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / 'notebooks/configs/h11_reciprocal_split_w1.yaml'
CFG = yaml.safe_load(CONFIG_PATH.read_text())
DATA = ROOT / CFG['data']['path']
H7_OUT = ROOT / CFG['cache']['h7_output']
H7_SCRIPT = ROOT / CFG['cache']['h7_runner']
H7_CONFIG = ROOT / CFG['cache']['h7_config']
H8_OUT = ROOT / CFG['cache']['h8_output']
H8_FULL = H8_OUT / 'full_train'
H8_SCRIPT = ROOT / CFG['cache']['h8_runner']
H8_CONFIG = ROOT / CFG['cache']['h8_config']
H9_SCRIPT = ROOT / CFG['cache']['h9_runner']
H9_CONFIG = ROOT / CFG['cache']['h9_config']
OUT = ROOT / CFG['output']['directory']
SEED = int(CFG['experiment']['seed'])
K_VALUES = tuple(CFG['experiment']['k_values'])
DIRECTIONS = {'A_to_B': (0, 1), 'B_to_A': (1, 0)}
COINS = ('i0', 'i1')
UNITS = ('batch', 'window')
CHANNELS = {'i0': slice(0, 4), 'i1': slice(4, 8)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump_json(path: Path, data):
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')


def write_csv(path: Path, rows):
    if not rows:
        Path(path).write_text('')
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.dont_write_bytecode = True
    spec.loader.exec_module(module)
    return module


H9 = load_module('h9_readonly_helpers_h11', H9_SCRIPT)
H8 = H9.H8


def npz_shape(path, member):
    with zipfile.ZipFile(path) as zf:
        with zf.open(f'{member}.npy') as f:
            version = np.lib.format.read_magic(f)
            shape, _, _ = np.lib.format._read_array_header(f, version)
    return tuple(shape)


def feature_paths():
    d = H8_FULL / 'full_features'
    names = ['batch_profiles', 'window_profiles', 'batch_seq', 'window_seq',
             'batch_fold', 'window_fold', 'window_index']
    return {n: d / f'{n}.npy' for n in names}


def validate_inputs():
    assert not OUT.exists(), f'refusing to overwrite H11 output: {OUT}'
    assert not (H8_FULL / '.running').exists(), 'H8 full cache has incomplete marker'
    h7_summary_path = H7_OUT / 'summary.json'
    h7_npz = H7_OUT / 'batch_profiles.npz'
    h8_summary_path = H8_FULL / 'full_summary.json'
    pilot_path = H8_OUT / 'pilot_summary.json'
    h7s = json.loads(h7_summary_path.read_text())
    h8s = json.loads(h8_summary_path.read_text())
    pilot = json.loads(pilot_path.read_text())
    assert h7s['status'] == 'COMPLETE'
    assert h8s['status'] == 'full_train_complete'
    assert h7s['source']['sha256'] == CFG['data']['expected_sha256']
    assert h8s['source_sha256_before'] == h8s['source_sha256_after'] == CFG['data']['expected_sha256']
    source_stat0 = DATA.stat()
    assert source_stat0.st_size == h7s['source']['size_bytes'] == h8s['source_size_bytes']
    source_sha = sha256(DATA)
    assert source_sha == CFG['data']['expected_sha256']

    expected = CFG['cache']['expected_hashes']
    paths = {
        'h7_runner': H7_SCRIPT, 'h7_config': H7_CONFIG,
        'h7_summary': h7_summary_path, 'h7_profiles_npz': h7_npz,
        'h8_runner': H8_SCRIPT, 'h8_config': H8_CONFIG,
        'h8_summary': h8_summary_path,
        'h8_full_scales': H8_FULL / 'full_rms_scales_by_fold.npy',
        'h8_batch_profiles': feature_paths()['batch_profiles'],
        'h8_window_profiles': feature_paths()['window_profiles'],
        'h8_batch_seq': feature_paths()['batch_seq'],
        'h8_window_seq': feature_paths()['window_seq'],
        'h8_batch_fold': feature_paths()['batch_fold'],
        'h8_window_fold': feature_paths()['window_fold'],
        'h8_window_index': feature_paths()['window_index'],
        'h9_runner': H9_SCRIPT, 'h9_config': H9_CONFIG,
    }
    actual_hashes = {name: sha256(path) for name, path in paths.items()}
    assert actual_hashes == expected, 'pinned H7/H8/H9 file hash mismatch'
    assert h7s['current_code_sha256'] == actual_hashes['h7_runner']
    assert h7s['current_config_sha256'] == actual_hashes['h7_config']
    assert h8s['code_config_provenance']['runner_sha256'] == actual_hashes['h8_runner']
    assert h8s['code_config_provenance']['config_sha256'] == actual_hashes['h8_config']
    assert h8s['folds']['scale_formula_id'] == H8.CFG['scale']['formula']
    assert h8s['source_sha256_before'] == source_sha

    z = np.load(h7_npz, allow_pickle=False)
    h7_seq = z['seq_ix']
    h7_fold = z['fold']
    h7_scales = z['scales']
    h7_profile_shape = npz_shape(h7_npz, 'profiles')
    h7_scale_summary = np.asarray(h7s['folds']['scales_for_evaluation_fold'], dtype=np.float64)
    assert h7_profile_shape == (10607, 8, 2048)
    assert h7_seq.shape == h7_fold.shape == (10607,)
    assert h7_scales.shape == h7_scale_summary.shape == (2, 2, 4)
    assert np.array_equal(h7_scales, h7_scale_summary)
    assert np.isfinite(h7_scales).all() and np.all(h7_scales[:, 1, :] > 0)
    assert h7s['folds']['assignment'] == 'row_group_index % 2; shuffled storage split, not clock time'
    assert h7s['definitions']['scale'] == 'opposite-fold RMS increments, pooled equally over instruments by group/index'

    arrays = {}
    for name, path in feature_paths().items():
        arrays[name] = np.load(path, mmap_mode='r')
    assert arrays['batch_profiles'].shape == (10607, 8, 64)
    assert arrays['window_profiles'].shape == (2121400, 8, 16)
    assert arrays['batch_seq'].shape == arrays['batch_fold'].shape == (10607,)
    assert arrays['window_seq'].shape == arrays['window_fold'].shape == arrays['window_index'].shape == (2121400,)
    assert np.array_equal(h7_seq, arrays['batch_seq'])
    groups = np.arange(len(h7_seq), dtype=np.int64)
    assert np.array_equal(h7_fold, groups % 2)
    assert np.array_equal(arrays['batch_fold'], groups % 5)
    assert np.array_equal(np.asarray(arrays['window_seq']).reshape(-1, 200),
                          np.repeat(h7_seq[:, None], 200, axis=1))
    assert np.array_equal(np.asarray(arrays['window_index']).reshape(-1, 200),
                          np.tile(np.arange(200), (len(h7_seq), 1)))
    assert np.array_equal(np.asarray(arrays['window_fold']).reshape(-1, 200),
                          np.repeat(np.asarray(arrays['batch_fold'])[:, None], 200, axis=1))
    assert [int(np.sum(h7_fold == h)) for h in (0, 1)] == CFG['split']['sequence_counts']
    assert pilot['pilot']['heldout_seq_ix']
    assert source_stat0.st_size == DATA.stat().st_size and source_stat0.st_mtime_ns == DATA.stat().st_mtime_ns
    scales = h7_scale_summary[:, 1, :].copy()
    assert scales.shape == (2, 4)
    free = shutil.disk_usage(OUT.parent).free
    assert free >= int(CFG['resources']['minimum_free_disk_gb'] * 1024**3)
    return h7s, h8s, pilot, arrays, h7_seq.astype(np.int64), h7_fold.astype(np.int8), scales, actual_hashes, paths, source_sha, source_stat0, free


def group_ids(seq, half, unit):
    group_ix = np.arange(len(seq)) if unit == 'batch' else np.arange(len(seq)) // 200
    fold = group_ix % 2
    return np.flatnonzero(fold == half)


def profile_view(arrays, unit, coin):
    key = f'{unit}_profiles'
    return arrays[key][:, CHANNELS[coin], :]


def ids_for_sequences(seq, unit, seq_set):
    mask = np.isin(seq, np.asarray(seq_set, dtype=np.int64))
    return np.flatnonzero(mask)


def direction_seed(direction):
    return SEED + (0 if direction == 'A_to_B' else 100_000)


def fit_seed_for(direction, unit):
    unit_ix = 0 if unit == 'batch' else 1
    return direction_seed(direction) + 1_000 + unit_ix * 100


def model_metrics(direction, unit, coin, heldout_half, seq, results, scales, fit_seed, train_seq, heldout_seq):
    rows, share_rows, medoid_rows = [], [], []
    for k in K_VALUES:
        r = results[('w1', k)]
        labels = np.asarray(r['pred'], dtype=np.int8)
        dist = np.asarray(r['dist'], dtype=np.float64)
        counts = []
        for cl in range(k):
            mask = labels == cl
            n = int(mask.sum())
            nseq = int(np.unique(seq[r['test_ids'][mask]]).size)
            counts.append({'cluster': cl, 'n_objects': n, 'share': n / len(labels), 'n_sequences': nseq})
            share_rows.append({'direction': direction, 'train_half': 1-heldout_half, 'heldout_half': heldout_half,
                               'unit': unit, 'coin': coin, 'k': k, 'cluster': cl,
                               'n_objects': n, 'share': n / len(labels), 'n_sequences': nseq})
        rows.append({'direction': direction, 'train_half': 1-heldout_half, 'heldout_half': heldout_half,
                     'unit': unit, 'coin': coin, 'k': k, 'grid_points': CFG['experiment']['fixed_grids'][unit],
                     'train_sequences': len(train_seq), 'heldout_sequences': len(heldout_seq),
                     'train_objects_for_medoids': len(r['train_ids']), 'heldout_objects': len(labels),
                     'heldout_mean_distortion': float(dist.mean()), 'heldout_median_distortion': float(np.median(dist)),
                     'heldout_silhouette': r['silhouette'] if k > 1 else None,
                     'silhouette_objects': int(len(r['sil_ids'])) if k > 1 else 0,
                     'min_heldout_cluster_n': min(x['n_objects'] for x in counts),
                     'min_heldout_cluster_share': min(x['share'] for x in counts),
                     'cluster_counts_json': json.dumps(counts, separators=(',', ':')),
                     'medoid_seq_ix_json': json.dumps(np.asarray(seq)[r['med_ids']].astype(int).tolist()),
                     'scale_by_dv_json': json.dumps(np.asarray(scales).tolist()), 'fit_seed': int(fit_seed)})
        for medoid_order, mid in enumerate(r['med_ids']):
            medoid_rows.append({'direction': direction, 'train_half': 1-heldout_half, 'heldout_half': heldout_half,
                                'unit': unit, 'coin': coin, 'k': k, 'medoid_order': medoid_order,
                                'medoid_object_id': int(mid), 'medoid_seq_ix': int(seq[mid]),
                                'medoid_window_index': int(mid % 200) if unit == 'window' else '',
                                'profile_json': json.dumps(np.asarray(r['med_profiles'][medoid_order]).tolist(), separators=(',', ':')),
                                'scale_by_dv_json': json.dumps(np.asarray(scales).tolist())})
    return rows, share_rows, medoid_rows


def main_models(arrays, seq_batch, seq_window, fold_group, scales, validation_rows):
    metrics, shares, medoids = [], [], []
    model_results = {}
    labels_out = {}
    train_plans, silhouette_plans = [], []
    for direction, (train_half, heldout_half) in DIRECTIONS.items():
        heldout_scale = scales[heldout_half]
        assert np.array_equal(heldout_scale, scales[heldout_half])
        direction_labels = {}
        for unit, seq in (('batch', seq_batch), ('window', seq_window)):
            group_ix = np.arange(len(seq)) if unit == 'batch' else np.arange(len(seq)) // 200
            hfold = group_ix % 2
            train_ids = np.flatnonzero(hfold == train_half)
            test_ids = np.flatnonzero(hfold == heldout_half)
            train_seq = np.unique(seq[train_ids]); heldout_seq = np.unique(seq[test_ids])
            assert len(train_seq) == CFG['split']['sequence_counts'][train_half]
            assert len(heldout_seq) == CFG['split']['sequence_counts'][heldout_half]
            seed = fit_seed_for(direction, unit)
            fit_ids = H9.choose_fit_ids(train_ids, seq, unit, seed)
            sil_ids = H9.silhouette_ids(test_ids, seq, seed + 91)
            assert len(sil_ids) == (100 if unit == 'batch' else 1000)
            train_plans.append({'direction': direction, 'unit': unit, 'fit_seed': seed,
                                'train_sequences': train_seq.tolist(), 'train_object_count': len(fit_ids),
                                'fit_object_ids': fit_ids.tolist()})
            for sid in np.unique(seq[sil_ids]):
                ix = sil_ids[seq[sil_ids] == sid]
                for object_id in ix:
                    validation_rows.append({'direction': direction, 'unit': unit, 'seq_ix': int(sid),
                                            'object_id': int(object_id),
                                            'window_index': int(object_id % 200) if unit == 'window' else ''})
            silhouette_plans.append({'direction': direction, 'unit': unit, 'silhouette_seed': seed + 91,
                                     'n_sequences': int(len(np.unique(seq[sil_ids]))), 'n_objects': len(sil_ids),
                                     'sequence_ids': np.unique(seq[sil_ids]).astype(int).tolist(),
                                     'window_indices': [int(x % 200) for x in sil_ids] if unit == 'window' else []})
            profiles_all = profile_view(arrays, unit, 'i0')
            rv_dummy = np.zeros((len(seq), 2), dtype=np.float32)
            test_ids = np.sort(test_ids); sil_ids = np.sort(sil_ids); fit_ids = np.sort(fit_ids)
            for coin in COINS:
                profiles = profiles_all if coin == 'i0' else profile_view(arrays, unit, coin)
                coin_scales = heldout_scale
                print(f'fit H11 {direction} {unit} {coin}: train_obj={len(fit_ids)} heldout_obj={len(test_ids)} seed={seed}', flush=True)
                result = H9.fit_scope(profiles, rv_dummy, coin_scales, fit_ids, test_ids, sil_ids, seed, modes=('w1',))
                model_results[(direction, unit, coin)] = result
                m, sh, md = model_metrics(direction, unit, coin, heldout_half, seq, result,
                                          coin_scales, seed, train_seq, heldout_seq)
                metrics.extend(m); shares.extend(sh); medoids.extend(md)
                for k in K_VALUES:
                    r = result[('w1', k)]
                    pred = np.asarray(r['pred'], dtype=np.int8)
                    assert len(pred) == len(test_ids) and len(r['dist']) == len(test_ids)
                    key = (direction, unit, coin, k)
                    direction_labels[key] = pred
                    labels_out[f'labels__{direction}__{unit}__{coin}__k{k}'] = pred
                labels_out[f'seq_ix__{direction}__{unit}'] = seq[test_ids].astype(np.int64)
                if unit == 'window':
                    labels_out[f'window_index__{direction}__{unit}'] = (test_ids % 200).astype(np.int16)
            # Compare i0/i1 only on the identical heldout object order.
            for k in K_VALUES:
                a = direction_labels[(direction, unit, 'i0', k)]
                b = direction_labels[(direction, unit, 'i1', k)]
                assert len(a) == len(b) == len(test_ids)
        print(f'H11 main fits complete: {direction}', flush=True)
    return metrics, shares, medoids, model_results, labels_out, train_plans, silhouette_plans


def cross_coin_rows(model_results, seq_batch, seq_window):
    rows = []
    for direction, (_, heldout_half) in DIRECTIONS.items():
        for unit, seq in (('batch', seq_batch), ('window', seq_window)):
            for k in K_VALUES:
                a = model_results[(direction, unit, 'i0')][('w1', k)]
                b = model_results[(direction, unit, 'i1')][('w1', k)]
                assert np.array_equal(a['test_ids'], b['test_ids'])
                ari = float(adjusted_rand_score(a['pred'], b['pred']))
                cont = np.zeros((k, k), dtype=np.int64)
                np.add.at(cont, (np.asarray(a['pred'], dtype=int), np.asarray(b['pred'], dtype=int)), 1)
                rows.append({'direction': direction, 'heldout_half': heldout_half, 'unit': unit, 'k': k,
                             'n_matched_heldout_objects': len(a['pred']), 'ari_i0_vs_i1': ari,
                             'contingency_i0_rows_i1_columns': json.dumps(cont.tolist(), separators=(',', ':')),
                             'interpretation': 'separately fitted fold-local labels; ARI only on matched heldout objects; k=1 is a trivial baseline'})
    return rows


def composition_rows(model_results, seq_batch, seq_window):
    summary_rows, per_seq_rows = [], []
    group_by_seq = {int(sid): i for i, sid in enumerate(seq_batch)}
    for direction, (_, heldout_half) in DIRECTIONS.items():
        for coin in COINS:
            b = model_results[(direction, 'batch', coin)]
            w = model_results[(direction, 'window', coin)]
            batch_seq = seq_batch[b[('w1', 1)]['test_ids']]
            window_ids = w[('w1', 1)]['test_ids']
            window_labels_by_id = np.full(len(seq_window), -1, dtype=np.int8)
            for k in K_VALUES:
                bl = np.asarray(b[('w1', k)]['pred'], dtype=int)
                wl = np.asarray(w[('w1', k)]['pred'], dtype=int)
                window_labels_by_id[window_ids] = wl.astype(np.int8)
                bmap = {int(s): int(l) for s, l in zip(batch_seq, bl)}
                cm = np.zeros((k, k), dtype=np.int64)
                entropies, batch_labels_for_ari, modal_labels_for_ari = [], [], []
                for sid in np.unique(batch_seq):
                    s = int(sid); bcl = bmap[s]
                    base = group_by_seq[s] * 200
                    labels = window_labels_by_id[base:base + 200]
                    assert np.all(labels >= 0), f'missing heldout window labels for seq {s} in {direction}'
                    counts = np.bincount(labels, minlength=k)
                    cm[bcl] += counts
                    p = counts[counts > 0] / counts.sum()
                    ent = float(-np.sum(p * np.log2(p))) if len(p) else 0.0
                    modal = int(np.argmax(counts))
                    entropies.append(ent)
                    batch_labels_for_ari.append(bcl); modal_labels_for_ari.append(modal)
                    per_seq_rows.append({'direction': direction, 'heldout_half': heldout_half, 'coin': coin,
                                         'k': k, 'seq_ix': s, 'batch_cluster': bcl,
                                         'window_cluster_counts_json': json.dumps(counts.tolist(), separators=(',', ':')),
                                         'modal_window_cluster': modal,
                                         'raw_id_equal_diagnostic_only': bool(modal == bcl),
                                         'raw_id_caveat': 'batch/window IDs are arbitrary from independent fits; equality is uninterpretable',
                                         'window_entropy_bits': ent})
                alignment_ari = float(adjusted_rand_score(batch_labels_for_ari, modal_labels_for_ari))
                summary_rows.append({'direction': direction, 'heldout_half': heldout_half, 'coin': coin, 'k': k,
                                     'n_heldout_sequences': len(batch_seq),
                                     'batch_rows_window_columns_counts_json': json.dumps(cm.tolist(), separators=(',', ':')),
                                     'batch_vs_modal_window_ari': alignment_ari,
                                     'contingency_caveat': 'raw label IDs are arbitrary; contingency is diagnostic only, use ARI for permutation-invariant alignment',
                                     'mean_window_entropy_bits': float(np.mean(entropies)),
                                     'median_window_entropy_bits': float(np.median(entropies))})
    return summary_rows, per_seq_rows


def stability_models(arrays, seq_batch, seq_window, scales):
    stab_rows, pairs, sample_rows, anchor_rows = [], [], [], []
    for direction, (train_half, heldout_half) in DIRECTIONS.items():
        dseed = direction_seed(direction)
        rng_anchor = np.random.default_rng(dseed + 30_001)
        held_seq = np.unique(seq_batch[np.arange(len(seq_batch)) % 2 == heldout_half])
        anchor_seq = np.sort(rng_anchor.choice(held_seq, size=CFG['stability']['anchor_sequences'], replace=False))
        anchor_rows.extend({'direction': direction, 'seq_ix': int(s), 'anchor_seed': dseed + 30_001} for s in anchor_seq)
        anchor_ids_by_unit = {'batch': ids_for_sequences(seq_batch, 'batch', anchor_seq)}
        wmask = np.isin(seq_window, anchor_seq)
        w_all_ids = np.flatnonzero(wmask)
        rng_w = np.random.default_rng(dseed + 30_002)
        selected_offsets = H8.sample_windows(seq_window[w_all_ids], rng_w,
                                             per_seq=CFG['stability']['window_anchor_windows_per_sequence'],
                                             max_seq=CFG['stability']['anchor_sequences'])
        anchor_ids_by_unit['window'] = np.sort(w_all_ids[selected_offsets])
        assert len(anchor_ids_by_unit['batch']) == 100 and len(anchor_ids_by_unit['window']) == 1000
        window_index = anchor_ids_by_unit['window'] % 200
        for sid, wi in zip(seq_window[anchor_ids_by_unit['window']], window_index):
            anchor_rows.append({'direction': direction, 'seq_ix': int(sid), 'window_index': int(wi),
                                'anchor_seed': dseed + 30_002})
        labels_by = {(coin, unit, k): [] for coin in COINS for unit in UNITS for k in K_VALUES}
        train_seq = np.unique(seq_batch[np.arange(len(seq_batch)) % 2 == train_half])
        for rep in range(CFG['stability']['resamples']):
            rng = np.random.default_rng(dseed + 40_000 + rep)
            chosen_seq = np.sort(rng.choice(train_seq, size=CFG['stability']['train_sequences_per_resample'], replace=False))
            sample_rows.append({'direction': direction, 'replicate': rep,
                                'train_seq_ix_json': json.dumps(chosen_seq.astype(int).tolist(), separators=(',', ':')),
                                'n_train_sequences': len(chosen_seq), 'sequence_seed': dseed + 40_000 + rep})
            for unit, seq in (('batch', seq_batch), ('window', seq_window)):
                train_ids_all = ids_for_sequences(seq, unit, chosen_seq)
                fit_seed = dseed + 50_000 + rep * 100 + (0 if unit == 'batch' else 10)
                fit_ids = H9.choose_fit_ids(train_ids_all, seq, unit, fit_seed)
                anchor_ids = anchor_ids_by_unit[unit]
                assert len(np.unique(seq[anchor_ids])) == 100
                rv_dummy = np.zeros((len(seq), 2), dtype=np.float32)
                for coin in COINS:
                    p = profile_view(arrays, unit, coin)
                    result = H9.fit_scope(p, rv_dummy, scales[heldout_half], fit_ids, anchor_ids,
                                          np.empty(0, dtype=np.int64), fit_seed, modes=('w1',))
                    for k in K_VALUES:
                        pred = np.asarray(result[('w1', k)]['pred'], dtype=np.int8)
                        assert len(pred) == len(anchor_ids)
                        labels_by[(coin, unit, k)].append(pred)
            print(f'H11 stability {direction} replicate={rep+1}/{CFG["stability"]["resamples"]}', flush=True)
        for (coin, unit, k), reps in labels_by.items():
            pair_ari = []
            for a in range(len(reps)):
                for b in range(a + 1, len(reps)):
                    ari = float(adjusted_rand_score(reps[a], reps[b]))
                    pair_ari.append(ari)
                    pairs.append({'direction': direction, 'coin': coin, 'unit': unit, 'k': k,
                                  'replicate_a': a, 'replicate_b': b, 'ari': ari})
            stab_rows.append({'direction': direction, 'train_half': train_half, 'heldout_half': heldout_half,
                              'coin': coin, 'unit': unit, 'k': k,
                              'n_sequence_resamples': len(reps), 'n_pairwise_ari': len(pair_ari),
                              'n_anchor_sequences': 100,
                              'n_anchor_objects': len(anchor_ids_by_unit[unit]),
                              'pairwise_ari_median': float(np.median(pair_ari)),
                              'pairwise_ari_q05': float(np.quantile(pair_ari, .05)),
                              'note': 'ARI across independently resampled whole-sequence train sets on the same heldout anchors; k=1 is a trivial baseline'})
    return stab_rows, pairs, sample_rows, anchor_rows


def plot_outputs(metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir = OUT / 'figures'; figdir.mkdir(parents=True, exist_ok=True)
    for unit in UNITS:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        for ax, coin in zip(axes, COINS):
            rows = [r for r in metrics if r['unit'] == unit and r['coin'] == coin]
            for direction, marker in (('A_to_B', 'o'), ('B_to_A', 's')):
                rr = sorted([r for r in rows if r['direction'] == direction], key=lambda r: r['k'])
                ax.plot([r['k'] for r in rr], [r['heldout_mean_distortion'] for r in rr], marker=marker, label=direction)
            ax.set_title(f'{coin} {unit}'); ax.set_xlabel('k'); ax.grid(alpha=.25); ax.legend(frameon=False)
        axes[0].set_ylabel('Heldout mean normalized W1 grid distance')
        fig.suptitle('Reciprocal half-split heldout distortion; folds are not pooled')
        fig.tight_layout(); fig.savefig(figdir / f'{unit}_heldout_distortion.png', dpi=140); plt.close(fig)


def run():
    if OUT.exists():
        raise FileExistsError(f'refusing to overwrite H11 output {OUT}')
    t0 = time.time()
    h7s, h8s, pilot, arrays, seq_batch, h7_fold, scales, input_hashes, input_paths, source_sha, source_stat, free = validate_inputs()
    OUT.mkdir(parents=True)
    marker = OUT / '.running'; marker.write_text('H11 running; incomplete until removed.\n')
    print('H11 preflight PASS; starting reciprocal model fits.', flush=True)
    validation_rows = []
    metrics, shares, medoids, model_results, labels_out, train_plans, silhouette_plans = main_models(
        arrays, seq_batch, np.asarray(arrays['window_seq']), h7_fold, scales, validation_rows)
    cross_coin = cross_coin_rows(model_results, seq_batch, np.asarray(arrays['window_seq']))
    comp_summary, comp_per_seq = composition_rows(model_results, seq_batch, np.asarray(arrays['window_seq']))
    print('H11 main heldout fits/compositions complete; starting stability.', flush=True)
    stability, stability_pairs, stability_samples, anchors = stability_models(
        arrays, seq_batch, np.asarray(arrays['window_seq']), scales)
    # Complete label accounting: each fold-direction has every heldout object exactly once per coin and k.
    for direction, (_, heldout_half) in DIRECTIONS.items():
        for unit, seq in (('batch', seq_batch), ('window', np.asarray(arrays['window_seq']))):
            expected_ids = group_ids(seq, heldout_half, unit)
            for coin in COINS:
                for k in K_VALUES:
                    name = f'labels__{direction}__{unit}__{coin}__k{k}'
                    assert name in labels_out and len(labels_out[name]) == len(expected_ids)
                    assert np.asarray(labels_out[name]).shape == (len(expected_ids),)
    write_csv(OUT / 'heldout_metrics.csv', metrics)
    write_csv(OUT / 'cluster_shares.csv', shares)
    write_csv(OUT / 'medoid_profiles.csv', medoids)
    write_csv(OUT / 'cross_coin_ari.csv', cross_coin)
    write_csv(OUT / 'batch_window_composition.csv', comp_summary)
    write_csv(OUT / 'batch_window_sequence_composition.csv', comp_per_seq)
    write_csv(OUT / 'stability.csv', stability)
    write_csv(OUT / 'stability_pairwise_ari.csv', stability_pairs)
    write_csv(OUT / 'stability_train_samples.csv', stability_samples)
    write_csv(OUT / 'stability_anchor_ids.csv', anchors)
    write_csv(OUT / 'silhouette_sample_ids.csv', validation_rows)
    write_csv(OUT / 'fit_samples.csv', [{'direction': r['direction'], 'unit': r['unit'], 'fit_seed': r['fit_seed'],
        'train_seq_ix_json': json.dumps(r['train_sequences'], separators=(',', ':')),
        'fit_object_ids_json': json.dumps(r['fit_object_ids'], separators=(',', ':')),
        'train_objects_for_medoids': r['train_object_count']} for r in train_plans])
    np.savez_compressed(OUT / 'heldout_labels.npz', **labels_out)
    plot_outputs(metrics)
    source_stat1 = DATA.stat()
    assert source_stat0_unchanged(source_stat, source_stat1)
    assert sha256(DATA) == source_sha, 'source changed during H11'
    # Rehash read-only H7/H8 inputs after fitting; any mutation aborts completion.
    for name, path in input_paths.items():
        assert sha256(path) == input_hashes[name], f'read-only H7/H8/H9 input changed: {name}'
    # Integrity summaries and recursive output file hashes.
    file_hashes = {str(p.relative_to(OUT)): sha256(p) for p in OUT.rglob('*')
                   if p.is_file() and p.name != '.running'}
    summary = {
        'status': 'h11_complete', 'source': str(DATA), 'source_sha256': source_sha,
        'source_size_bytes': source_stat1.st_size,
        'h11_runner_sha256': sha256(Path(__file__)), 'h11_fit_runner_sha256': sha256(Path(__file__)),
        'h11_reporting_runner_sha256': sha256(Path(__file__)), 'h11_config_sha256': sha256(CONFIG_PATH),
        'h7_hashes': {k: v for k, v in input_hashes.items() if k.startswith('h7_')},
        'h7_run_provenance': {'full_run_code_sha256': h7s['full_run_code_sha256'],
                              'full_run_config_sha256': h7s['full_run_config_sha256'],
                              'current_code_sha256': h7s['current_code_sha256'],
                              'current_config_sha256': h7s['current_config_sha256']},
        'h8_hashes': {k: v for k, v in input_hashes.items() if k.startswith('h8_')},
        'h9_method_hashes': {k: v for k, v in input_hashes.items() if k.startswith('h9_')},
        'split': {'rule': CFG['split']['rule'], 'A_to_B': {'train_half': 0, 'heldout_half': 1, 'n_train_sequences': 5304, 'n_heldout_sequences': 5303},
                  'B_to_A': {'train_half': 1, 'heldout_half': 0, 'n_train_sequences': 5303, 'n_heldout_sequences': 5304},
                  'direction_scales_by_dv': {'A_to_B': scales[1].tolist(), 'B_to_A': scales[0].tolist()},
                  'scale_note': 'H7 scales_for_evaluation_fold[heldout_half][dv]; trained only on opposite half and pooled equally over i0/i1'},
        'h7_scale_formula_id': CFG['cache']['scale_formula_id'], 'h10_grid_gate': 'explicitly ignored as authorized; no exact W1 or grid tuning was performed',
        'grids': CFG['experiment']['fixed_grids'], 'k_values': list(K_VALUES),
        'fit_config': CFG['fit'], 'silhouette_config': CFG['silhouette'], 'stability_config': CFG['stability'],
        'seed': SEED, 'seed_rules': {'main_fit': 'seed + direction offset + 1000 + unit index*100; same fit seed across i0/i1',
            'A_to_B_offset': 0, 'B_to_A_offset': 100000, 'stability_train_seq': 'direction seed + 40000 + replicate',
            'stability_fit': 'direction seed + 50000 + replicate*100 + unit offset'},
        'counts': {'heldout_metric_rows': len(metrics), 'expected_metric_rows': 32,
                   'cluster_share_rows': len(shares), 'medoid_profile_rows': len(medoids),
                   'cross_coin_rows': len(cross_coin), 'composition_rows': len(comp_summary),
                   'per_sequence_composition_rows': len(comp_per_seq), 'stability_rows': len(stability),
                   'stability_pairwise_rows': len(stability_pairs), 'silhouette_sample_ids': len(validation_rows),
                   'directions': len(DIRECTIONS), 'unique_sequence_ids': len(np.unique(seq_batch))},
        'scale_assignments': {'A_to_B_heldout_half': 1, 'B_to_A_heldout_half': 0,
                              'scales_shape': [2, 4], 'same_scale_applied_to_i0_i1': True},
        'validation_note': 'Heldout mean/median distortion use all heldout objects; silhouette uses the deterministic H9 sample, and k=1 silhouette is N/A.',
        'stability_note': '10 whole-sequence resamples of 50 training sequences; labels compared on fixed heldout anchors; window anchor indices are shared across instruments within direction.',
        'cross_coin_note': 'ARI compares independently fitted i0/i1 labels only on matched heldout objects within direction; k=1 is trivial. No cluster IDs are compared across directions.',
        'outputs_sha256': file_hashes, 'runtime_seconds': time.time() - t0, 'disk_free_before_bytes': free,
        'h8_h9_read_only': True}
    dump_json(OUT / 'summary.json', summary)
    marker.unlink()
    print(f'H11 complete: {len(metrics)} model metrics; output {OUT}', flush=True)


def source_stat0_unchanged(before, after):
    return before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--help-design', action='store_true', help='print split, fit, and validation design')
    ap.add_argument('--preflight-only', action='store_true', help='validate source/cache provenance and shapes without fitting')
    args = ap.parse_args()
    if args.help_design:
        print(json.dumps(CFG, indent=2))
        return
    if args.preflight_only:
        result = validate_inputs()
        print(json.dumps({'preflight': 'PASS', 'source_sha256': result[9],
                          'sequence_counts': CFG['split']['sequence_counts'],
                          'h7_h8_h9_hashes': result[7]}, indent=2))
        return
    run()


if __name__ == '__main__':
    main()
