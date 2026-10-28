"""H3 descriptive checks for trade-related features; no row-level outputs."""
from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
import scipy
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[4]
CONFIG = ROOT / 'participants/anabol/notebooks/configs/h3_dp_dv_semantics.yaml'
INSTS = (0, 1)
FAMILIES = ('p', 'v', 'dp', 'dv')
TRADE = [f'i{i}_{fam}{j}' for i in INSTS for fam in ('dp', 'dv') for j in range(4)]
COMPARISON = {
    f'i{i}_{fam}{j}': [f'i{i}_{ref}{k}' for k in range(22)]
    for i in INSTS for fam, ref in (('dp', 'p'), ('dv', 'v')) for j in range(4)
}
ALL_COLUMNS = [f'i{i}_{fam}{j}' for i in INSTS for fam in FAMILIES
               for j in range(22 if fam in ('p', 'v') else 4)]
Q_LEVELS = (1, 5, 25, 50, 75, 95, 99)
Q_NAMES = ['q01', 'q05', 'q25', 'q50', 'q75', 'q95', 'q99']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def describe(values):
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if not len(a):
        return {'defined_sequences': 0, 'total_sequences': int(len(values)),
                'q05': None, 'q50': None, 'q95': None}
    return {'defined_sequences': int(len(a)), 'total_sequences': int(len(values)),
            'q05': float(np.quantile(a, .05)), 'q50': float(np.quantile(a, .5)),
            'q95': float(np.quantile(a, .95))}


def spearman(x, y, rx, ry):
    """Pairwise-complete Spearman; cached full-sequence ranks where valid."""
    known = np.isfinite(x) & np.isfinite(y)
    n_used = int(known.sum())
    if n_used < 3:
        return np.nan, n_used
    if known.all():
        a, b = rx, ry
    else:
        a, b = rankdata(x[known], method='average'), rankdata(y[known], method='average')
    if a.std() == 0 or b.std() == 0:
        return np.nan, n_used
    return float(np.corrcoef(a, b)[0, 1]), n_used


def unchanged_runs(state):
    mask = state == 0
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)


def run(config_path=CONFIG):
    cfg = yaml.safe_load(Path(config_path).read_text())
    plan = ROOT / cfg['prior']['plan']
    assert digest(plan) == cfg['prior']['sha256'], 'Frozen H3 plan changed before scan'
    started = datetime.now(timezone.utc).isoformat()
    start_time = time.monotonic()
    source = Path(cfg['data']['train_path'])
    source_stat = source.stat()
    with source.open('rb') as f:
        assert f.read(4) == b'PAR1'
        f.seek(-4, 2)
        assert f.read(4) == b'PAR1'
    pf = pq.ParquetFile(source)
    n = cfg['experiment']['expected_sequences']
    rows = cfg['experiment']['rows_per_sequence']
    assert pf.num_row_groups == n and pf.metadata.num_rows == n * rows
    schema_names = pf.schema_arrow.names
    assert all(name in schema_names for name in ['seq_ix', 'step_in_seq', *ALL_COLUMNS])
    for name in ALL_COLUMNS:
        assert pf.schema_arrow.field(name).type == pa.float32(), f'{name} must be float32'
    assert pa.types.is_integer(pf.schema_arrow.field('seq_ix').type)
    assert pa.types.is_integer(pf.schema_arrow.field('step_in_seq').type)
    assert all(pf.metadata.row_group(i).num_rows == rows for i in range(n))

    out = ROOT / cfg['output']['directory']
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ('summary.json', 'aggregates.npz')):
        raise FileExistsError(f'H3 aggregate output exists: {out}')
    m, steps = len(TRADE), rows - 1
    per = {k: np.full((n, m), np.nan) for k in
           ('finite_count', 'unknown_value_count', 'zero_count', 'negative_count', 'positive_count',
            'distinct_count', 'zero_share', 'negative_share', 'positive_share',
            'distinct_share', 'update_share', 'eligible_pairs',
            'unknown_pairs', 'updated_pairs', 'run_q50', 'run_q95', 'run_max')}
    per['quantiles'] = np.full((n, m, len(Q_LEVELS)), np.nan)
    assoc = np.full((n, m, 2), np.nan)  # median absolute rho across 22 refs; defined count
    comparison_n_used = np.zeros((n, m, 22), dtype=np.int32)
    pair_corrs = np.full((n, 2, 8, 8), np.nan)
    pair_n_used = np.zeros((n, 2, 8, 8), dtype=np.int32)
    seq_ids = np.empty(n, dtype=np.int64)
    null_values = 0
    expected_steps = np.arange(rows, dtype=np.int64)
    cols = ['seq_ix', 'step_in_seq', *ALL_COLUMNS]
    feature_index = {name: idx for idx, name in enumerate(ALL_COLUMNS)}

    for seq_index in range(n):
        table = pf.read_row_group(seq_index, columns=cols)
        seq = table['seq_ix'].to_numpy(zero_copy_only=False)
        step = table['step_in_seq'].to_numpy(zero_copy_only=False)
        assert len(step) == rows and np.all(seq == seq[0])
        assert np.array_equal(step, expected_steps), f'Sequence {seq_index}: invalid steps'
        seq_ids[seq_index] = int(seq[0])
        x = np.stack([table[name].to_numpy(zero_copy_only=False) for name in ALL_COLUMNS])
        assert x.dtype == np.float32 and x.shape == (len(ALL_COLUMNS), rows)
        null_values += sum(table[name].null_count for name in ALL_COLUMNS)
        if np.isfinite(x).all():
            ranks = rankdata(x, axis=1, method='average')
        else:
            ranks = np.full(x.shape, np.nan, dtype=np.float64)
            for row_index, vals in enumerate(x):
                finite = np.isfinite(vals)
                if finite.any():
                    ranks[row_index, finite] = rankdata(vals[finite], method='average')

        for ti, name in enumerate(TRADE):
            vals = x[feature_index[name]]
            finite = np.isfinite(vals)
            v = vals[finite].astype(np.float64)
            count = int(finite.sum())
            per['finite_count'][seq_index, ti] = count
            per['unknown_value_count'][seq_index, ti] = rows - count
            if count:
                per['zero_share'][seq_index, ti] = np.mean(v == 0)
                per['negative_share'][seq_index, ti] = np.mean(v < 0)
                per['positive_share'][seq_index, ti] = np.mean(v > 0)
                per['distinct_count'][seq_index, ti] = np.unique(v).size
                per['distinct_share'][seq_index, ti] = per['distinct_count'][seq_index, ti] / count
                per['zero_count'][seq_index, ti] = np.sum(v == 0)
                per['negative_count'][seq_index, ti] = np.sum(v < 0)
                per['positive_count'][seq_index, ti] = np.sum(v > 0)
                per['quantiles'][seq_index, ti] = np.quantile(v, np.array(Q_LEVELS) / 100)
            known = finite[1:] & finite[:-1]
            changed = known & (vals[1:].view(np.uint32) != vals[:-1].view(np.uint32))
            unchanged = known & ~changed
            eligible, unknown, updated = int(known.sum()), int((~known).sum()), int(changed.sum())
            per['eligible_pairs'][seq_index, ti] = eligible
            per['unknown_pairs'][seq_index, ti] = unknown
            per['updated_pairs'][seq_index, ti] = updated
            per['update_share'][seq_index, ti] = updated / eligible if eligible else np.nan
            state = np.where(~known, -1, np.where(changed, 1, 0))
            runs = unchanged_runs(state)
            if len(runs):
                per['run_q50'][seq_index, ti] = np.quantile(runs, .5)
                per['run_q95'][seq_index, ti] = np.quantile(runs, .95)
                per['run_max'][seq_index, ti] = int(runs.max())

            ref_family = 'p' if '_dp' in name else 'v'
            ref_names = [f'{name.split("_")[0]}_{ref_family}{j}' for j in range(22)]
            pair_results = [spearman(vals, x[feature_index[ref]], ranks[feature_index[name]],
                                     ranks[feature_index[ref]]) for ref in ref_names]
            rhos = np.array([item[0] for item in pair_results])
            comparison_n_used[seq_index, ti] = [item[1] for item in pair_results]
            defined = rhos[np.isfinite(rhos)]
            assoc[seq_index, ti] = [np.median(np.abs(defined)) if len(defined) else np.nan,
                                    len(defined)]

        for ii, inst in enumerate(INSTS):
            inst_trade = [f'i{inst}_{fam}{j}' for fam in ('dp', 'dv') for j in range(4)]
            for a in range(8):
                for b in range(a + 1, 8):
                    ia, ib = feature_index[inst_trade[a]], feature_index[inst_trade[b]]
                    rho, n_used = spearman(x[ia], x[ib], ranks[ia], ranks[ib])
                    pair_corrs[seq_index, ii, a, b] = pair_corrs[seq_index, ii, b, a] = rho
                    pair_n_used[seq_index, ii, a, b] = pair_n_used[seq_index, ii, b, a] = n_used
                vals = x[feature_index[inst_trade[a]]]
                finite_vals = vals[np.isfinite(vals)]
                pair_n_used[seq_index, ii, a, a] = len(finite_vals)
                pair_corrs[seq_index, ii, a, a] = (1.0 if len(finite_vals) >= 3
                                                        and ranks[feature_index[inst_trade[a]]][np.isfinite(vals)].std() > 0
                                                        else np.nan)
        assert np.all(per['eligible_pairs'][seq_index] + per['unknown_pairs'][seq_index] == steps)
        assert np.all(per['updated_pairs'][seq_index] <= per['eligible_pairs'][seq_index])
        if (seq_index + 1) % cfg['experiment']['progress_every'] == 0 or seq_index + 1 == n:
            print(f"H3 sequences {seq_index + 1}/{n}; elapsed {time.monotonic()-start_time:.1f}s", flush=True)

    assert len(np.unique(seq_ids)) == n, 'Duplicate seq_ix'
    assert source_stat.st_size == source.stat().st_size and source_stat.st_mtime_ns == source.stat().st_mtime_ns
    assert digest(plan) == cfg['prior']['sha256'], 'Frozen H3 plan changed during scan'
    assert np.all(per['finite_count'] + per['unknown_value_count'] == rows)
    assert np.all(per['eligible_pairs'] + per['unknown_pairs'] == steps)
    assert np.all(per['updated_pairs'] <= per['eligible_pairs'])
    assert pair_corrs.shape == (n, 2, 8, 8)
    assert comparison_n_used.shape == (n, m, 22)
    assert pair_n_used.shape == (n, 2, 8, 8)
    assert np.all(comparison_n_used <= rows) and np.all(pair_n_used <= rows)
    assert np.all(pair_n_used == np.swapaxes(pair_n_used, 2, 3))
    assert np.all(np.nan_to_num(assoc[:, :, 1]) <= 22)
    assert np.allclose(pair_corrs, np.swapaxes(pair_corrs, 2, 3), equal_nan=True)

    summary = {
        'experiment': cfg['experiment']['id'], 'status': 'COMPLETE',
        'started_utc': started, 'finished_utc': datetime.now(timezone.utc).isoformat(),
        'elapsed_seconds': time.monotonic() - start_time,
        'source': {'path': str(source), 'size_bytes': source_stat.st_size,
                   'mtime_ns': source_stat.st_mtime_ns, 'rows': int(n*rows),
                   'sequences': int(n), 'rows_per_sequence': int(rows),
                   'within_sequence_pairs': int(n*steps),
                   'schema_sha256': hashlib.sha256(str(pf.schema_arrow).encode()).hexdigest()},
        'plan_sha256': cfg['prior']['sha256'], 'code_sha256': digest(__file__),
        'config_sha256': digest(config_path), 'sampling': 'full TRAIN census; no RNG',
        'columns_read': ['seq_ix', 'step_in_seq', *ALL_COLUMNS],
        'targets_valid_test_models_used': False, 'raw_rows_saved': False,
        'null_feature_values': int(null_values),
        'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                     'pyarrow': pa.__version__, 'pyyaml': yaml.__version__, 'scipy': scipy.__version__},
        'sequences': {}, 'pooled_basic_counts': {},
        'comparison_associations': {}, 'trade_pair_associations': {}
    }
    for k in ('zero_share', 'negative_share', 'positive_share', 'distinct_share', 'update_share',
              'run_q50', 'run_q95', 'run_max'):
        summary['sequences'][k] = {name: describe(per[k][:, j]) for j, name in enumerate(TRADE)}
    summary['sequences']['finite_count'] = {name: describe(per['finite_count'][:, j]) for j, name in enumerate(TRADE)}
    summary['sequences']['unknown_value_count'] = {name: describe(per['unknown_value_count'][:, j]) for j, name in enumerate(TRADE)}
    summary['sequences']['eligible_pairs'] = {name: describe(per['eligible_pairs'][:, j]) for j, name in enumerate(TRADE)}
    summary['sequences']['unknown_pairs'] = {name: describe(per['unknown_pairs'][:, j]) for j, name in enumerate(TRADE)}
    summary['sequences']['updated_pairs'] = {name: describe(per['updated_pairs'][:, j]) for j, name in enumerate(TRADE)}
    summary['pooled_basic_counts'] = {
        name: {
            'finite': int(np.nansum(per['finite_count'][:, j])),
            'zero': int(np.nansum(per['zero_count'][:, j])),
            'negative': int(np.nansum(per['negative_count'][:, j])),
            'positive': int(np.nansum(per['positive_count'][:, j])),
            'distinct_value_counts_sum': int(np.nansum(per['distinct_count'][:, j])),
            'eligible_pairs': int(np.nansum(per['eligible_pairs'][:, j])),
            'unknown_pairs': int(np.nansum(per['unknown_pairs'][:, j])),
            'updated_pairs': int(np.nansum(per['updated_pairs'][:, j])),
            'zero_share': float(np.nansum(per['zero_count'][:, j]) / np.nansum(per['finite_count'][:, j])) if np.nansum(per['finite_count'][:, j]) else None,
            'negative_share': float(np.nansum(per['negative_count'][:, j]) / np.nansum(per['finite_count'][:, j])) if np.nansum(per['finite_count'][:, j]) else None,
            'positive_share': float(np.nansum(per['positive_count'][:, j]) / np.nansum(per['finite_count'][:, j])) if np.nansum(per['finite_count'][:, j]) else None,
            'update_share': float(np.nansum(per['updated_pairs'][:, j]) / np.nansum(per['eligible_pairs'][:, j])) if np.nansum(per['eligible_pairs'][:, j]) else None,
        } for j, name in enumerate(TRADE)}
    summary['sequences']['value_quantiles'] = {
        name: {qname: describe(per['quantiles'][:, j, qi]) for qi, qname in enumerate(Q_NAMES)}
        for j, name in enumerate(TRADE)}
    for j, name in enumerate(TRADE):
        ref_names = [f'{name.split("_")[0]}_{'p' if '_dp' in name else 'v'}{k}' for k in range(22)]
        summary['comparison_associations'][name] = {
            'reference_family': 'p' if '_dp' in name else 'v',
            'absolute_rho_median_across_22': describe(assoc[:, j, 0]),
            'defined_reference_correlations_per_sequence': describe(assoc[:, j, 1]),
            'correlation_n_used_by_reference': {ref: describe(comparison_n_used[:, j, k])
                                                for k, ref in enumerate(ref_names)},
            'total_reference_fields': 22}
    for ii, inst in enumerate(INSTS):
        names = [f'i{inst}_{fam}{j}' for fam in ('dp', 'dv') for j in range(4)]
        summary['trade_pair_associations'][f'i{inst}'] = {}
        for a in range(8):
            for b in range(a + 1, 8):
                key = f'{names[a]}__{names[b]}'
                vals = pair_corrs[:, ii, a, b]
                summary['trade_pair_associations'][f'i{inst}'][key] = {
                    'rho': describe(vals), 'n_used': describe(pair_n_used[:, ii, a, b])}
    np.savez_compressed(out / 'aggregates.npz', seq_ids=seq_ids, trade_fields=np.array(TRADE),
                        **per, comparison_association=assoc, comparison_n_used=comparison_n_used,
                        pair_corrs=pair_corrs, pair_n_used=pair_n_used)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(f"H3 COMPLETE: {n} sequences, {n*steps} transitions; elapsed {summary['elapsed_seconds']:.1f}s", flush=True)
    return summary


if __name__ == '__main__':
    run()
