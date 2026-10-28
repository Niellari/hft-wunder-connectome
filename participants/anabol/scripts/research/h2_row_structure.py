"""H2: approved within-batch row census. Units are row steps, never clock time."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[4]
CONFIG = ROOT / 'participants/anabol/notebooks/configs/h2_row_structure.yaml'
FAMILIES = ('p', 'v', 'dp', 'dv')
FEATURES = [f'i{i}_{f}{j}' for i in (0, 1) for f in FAMILIES
            for j in range(22 if f in ('p', 'v') else 4)] + [f'a{j}' for j in range(8)]
GROUPS = [f'i{i}_{f}' for i in (0, 1) for f in FAMILIES] + [f'a{j}' for j in range(8)]
GROUPS += ['i0_market', 'i1_market', 'all_market', 'all_a']
JOINTS = [*FAMILIES, 'market']
COLS = [[k for k, name in enumerate(FEATURES) if name.startswith(g)] for g in GROUPS[:8]]
COLS += [[104+j] for j in range(8)]
COLS += [list(range(52)), list(range(52, 104)), list(range(104)), list(range(104, 112))]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def transitions(x):
    """Known finite changes dominate partial family missingness; otherwise unknown."""
    finite = np.isfinite(x)
    known = finite[:, 1:] & finite[:, :-1]
    bits = x.view(np.uint32)
    changed = known & (bits[:, 1:] != bits[:, :-1])
    state = np.empty((len(GROUPS), x.shape[1]-1), dtype=np.int8)
    partial_unknown = []
    for j, cols in enumerate(COLS):
        any_changed = changed[cols].any(axis=0)
        all_known = known[cols].all(axis=0)
        state[j] = np.where(any_changed, 1, np.where(all_known, 0, -1))
        partial_unknown.append(int((~all_known).sum()))
    return state, known, changed, partial_unknown


def intervals(state):
    """Unchanged-transition runs; gaps between known changes cannot cross unknowns."""
    mask = state == 0
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    runs = stops - starts
    censored = ((starts == 0) | (stops == len(state))
                | (state[np.maximum(starts-1, 0)] == -1)
                | (state[np.minimum(stops, len(state)-1)] == -1))
    changes = np.flatnonzero(state == 1)
    unknown_prefix = np.cumsum(state == -1)
    gaps = np.diff(changes)[np.diff(unknown_prefix[changes]) == 0]
    assert int(runs.sum()) == int(mask.sum())
    return runs, gaps, int(censored.sum())


def length_stats(values):
    if not len(values):
        return [0., np.nan, np.nan, np.nan, np.nan]
    return [len(values), float(values.mean()), float(np.median(values)),
            float(np.quantile(values, .9)), int(values.max())]


def describe(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not len(values):
        return {'n': 0}
    return dict(n=len(values), mean=float(values.mean()),
                **{f'q{q:02d}': float(np.quantile(values, q/100))
                   for q in (0, 5, 25, 50, 75, 95, 100)})


def histogram_stats(counts):
    n = int(counts.sum())
    if not n:
        return {'n': 0}
    lengths, cumulative = np.arange(len(counts)), counts.cumsum()
    return {'n': n, 'mean': float(counts @ lengths / n),
            **{f'q{q:02d}': int(np.searchsorted(cumulative, max(1, int(np.ceil(n*q/100)))))
               for q in (5, 50, 90, 95, 99, 100)},
            'top_lengths': [[int(j), int(counts[j])] for j in np.argsort(counts)[-5:][::-1]
                            if counts[j]]}


def joint_counts(left, right):
    known = (left >= 0) & (right >= 0)
    counts = np.bincount(left[known] + 2*right[known], minlength=4)
    result = np.r_[counts, (~known).sum()]
    assert int(result.sum()) == len(left)
    return result


def run(config_path=CONFIG):
    cfg = yaml.safe_load(Path(config_path).read_text())
    plan = ROOT / cfg['prior']['plan']
    assert digest(plan) == cfg['prior']['sha256'], 'Frozen prior must match before scan'
    started = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    override = os.environ.get(cfg['data']['environment_override'])
    path = Path(override or ROOT / cfg['data']['train_path'])
    with path.open('rb') as handle:
        assert handle.read(4) == b'PAR1'
        handle.seek(-4, 2)
        assert handle.read(4) == b'PAR1'
    pf = pq.ParquetFile(path)
    rows = cfg['experiment']['rows_per_batch']
    n = cfg['experiment']['expected_batches']
    bins = cfg['experiment']['position_bins']
    assert pf.num_row_groups == n and pf.metadata.num_rows == rows*n
    assert pf.schema_arrow.names == ['seq_ix', 'step_in_seq', 'need_prediction', *FEATURES, 't0', 't1']
    assert all(pf.schema_arrow.field(name).type == pa.float32() for name in FEATURES)
    assert all(pf.metadata.row_group(i).num_rows == rows for i in range(n))
    out = ROOT / cfg['output']['directory']
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'summary.json').exists() or (out / 'aggregates.npz').exists():
        raise FileExistsError('H2 aggregates already exist; avoid silently replacing a census')
    g, steps = len(GROUPS), rows-1
    counts = np.zeros((n, g, 3), dtype=np.int64)  # unchanged, changed, unknown
    partial = np.zeros((n, g), dtype=np.int64)
    run_stats = np.full((n, g, 5), np.nan)
    gap_stats = np.full((n, g, 5), np.nan)
    censored_runs = np.zeros((n, g), dtype=np.int64)
    run_hist = np.zeros((g, rows), dtype=np.int64)
    gap_hist = np.zeros_like(run_hist)
    joints = np.zeros((n, len(JOINTS), 5), dtype=np.int64)
    feature_changed = np.zeros(112, dtype=np.int64)
    feature_unknown = np.zeros(112, dtype=np.int64)
    a_corr_step = np.full((n, 8), np.nan)
    a_no_market = np.full((n, 8, 6), np.nan)  # n, mean, std, q10, median, q90
    a_condition = np.zeros((n, 8, 2, 3), dtype=np.int64)
    position_counts = np.zeros((g, bins, 3), dtype=np.int64)
    ids = np.empty(n, dtype=np.int64)
    null_values = 0
    positions = np.arange(1, rows)*bins // rows
    expected_steps = np.arange(rows)
    source_stat = path.stat()
    for batch in range(n):
        table = pf.read_row_group(batch, columns=['seq_ix', 'step_in_seq', *FEATURES])
        seq, step = table['seq_ix'].to_numpy(), table['step_in_seq'].to_numpy()
        assert len(step) == rows and np.all(seq == seq[0])
        assert np.array_equal(step, expected_steps), f'Batch {batch}: invalid row order'
        ids[batch] = seq[0]
        x = np.stack([table[name].to_numpy() for name in FEATURES])
        assert x.dtype == np.float32
        null_values += sum(table[name].null_count for name in FEATURES)
        state, known, changed, partly_unknown = transitions(x)
        feature_changed += changed.sum(axis=1)
        feature_unknown += (~known).sum(axis=1)
        partial[batch] = partly_unknown
        for j, s in enumerate(state):
            counts[batch, j] = [(s == code).sum() for code in (0, 1, -1)]
            runs, gaps, censored = intervals(s)
            run_hist[j] += np.bincount(runs, minlength=rows)
            gap_hist[j] += np.bincount(gaps, minlength=rows)
            run_stats[batch, j], gap_stats[batch, j] = length_stats(runs), length_stats(gaps)
            censored_runs[batch, j] = censored
            for k, code in enumerate((0, 1, -1)):
                position_counts[j, :, k] += np.bincount(positions[s == code], minlength=bins)
        for j in range(len(JOINTS)):
            left, right = (j, j+4) if j < 4 else (16, 17)
            joints[batch, j] = joint_counts(state[left], state[right])
        no_market = state[18] == 0
        for a in range(8):
            vals = x[104+a].astype(np.float64)
            finite = np.isfinite(vals)
            v, pos = vals[finite], expected_steps[finite].astype(np.float64)
            if len(v) > 1 and v.std() > 0 and pos.std() > 0:
                a_corr_step[batch, a] = np.corrcoef(v, pos)[0, 1]
            selected = vals[1:][no_market & finite[1:]]
            if len(selected):
                a_no_market[batch, a] = [len(selected), selected.mean(), selected.std(),
                                        *np.quantile(selected, [.1, .5, .9])]
            else:
                a_no_market[batch, a, 0] = 0
            for market_state in (0, 1):
                a_condition[batch, a, market_state] = [
                    ((state[18] == market_state) & (state[8+a] == code)).sum()
                    for code in (0, 1, -1)]
        assert np.all(counts[batch].sum(axis=1) == steps)
        assert np.all(joints[batch].sum(axis=1) == steps)
        if (batch+1) % cfg['experiment']['progress_every'] == 0 or batch+1 == n:
            print(f'H2 batches {batch+1}/{n}; elapsed {time.monotonic()-start:.1f}s', flush=True)
    assert len(np.unique(ids)) == n, 'Duplicate seq_ix'
    assert np.all(run_hist @ np.arange(rows) == counts[:, :, 0].sum(axis=0))
    assert np.all(run_hist.sum(axis=1) == run_stats[:, :, 0].sum(axis=0))
    assert np.all(gap_hist.sum(axis=1) == gap_stats[:, :, 0].sum(axis=0))
    assert np.array_equal(position_counts.sum(axis=1), counts.sum(axis=0))
    assert source_stat.st_size == path.stat().st_size and source_stat.st_mtime_ns == path.stat().st_mtime_ns
    assert digest(plan) == cfg['prior']['sha256'], 'Prior changed during scan'
    pooled = counts.sum(axis=0)
    rates = np.divide(counts[:, :, 1], counts[:, :, :2].sum(axis=2),
                      out=np.full((n, g), np.nan), where=counts[:, :, :2].sum(axis=2) > 0)
    result = {
        'experiment': 'H2', 'status': 'COMPLETE', 'started_utc': started,
        'finished_utc': datetime.now(timezone.utc).isoformat(),
        'elapsed_seconds': time.monotonic()-start, 'seed': None, 'sampling': 'full census; no RNG',
        'prior_written_before_scan': True, 'prior_sha256_at_scan': cfg['prior']['sha256'],
        'prior_original_sha256': cfg['prior']['original_sha256'],
        'code_sha256': digest(__file__), 'config_sha256': digest(config_path),
        'source': {'selector': cfg['data']['environment_override'] if override else 'configured relative path',
                   'size_bytes': source_stat.st_size, 'mtime_ns': source_stat.st_mtime_ns,
                   'rows': n*rows, 'batches': n, 'rows_per_batch': rows,
                   'within_batch_pairs': n*steps, 'feature_schema': FEATURES,
                   'arrow_schema_sha256': hashlib.sha256(str(pf.schema_arrow).encode()).hexdigest()},
        'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                     'pyarrow': pa.__version__, 'pyyaml': yaml.__version__},
        'environment': 'Existing installed Python; uv/OmegaConf unavailable; no packages installed',
        'state_order': ['unchanged', 'changed', 'unknown'],
        'length_stat_order': ['n', 'mean', 'median', 'q90', 'max'],
        'joint_order': ['neither', 'i0_only', 'i1_only', 'both', 'unknown'],
        'a_condition_axes': ['batch', 'a', 'market state 0/1', 'a unchanged/changed/unknown'],
        'null_feature_values': null_values,
        'feature_unknown_transitions': dict(zip(FEATURES, map(int, feature_unknown))),
        'feature_changed_transitions': dict(zip(FEATURES, map(int, feature_changed))),
        'groups': {}, 'joints': {}, 'a_exploratory': {},
    }
    for j, name in enumerate(GROUPS):
        denom = int(pooled[j, :2].sum())
        result['groups'][name] = {
            'pooled_counts': list(map(int, pooled[j])),
            'pooled_change_rate': float(pooled[j, 1]/denom) if denom else None,
            'equal_batch_change_rate': describe(rates[:, j]),
            'any_unknown_feature_pairs': int(partial[:, j].sum()),
            'pooled_stable_run_lengths': histogram_stats(run_hist[j]),
            'pooled_change_step_gaps': histogram_stats(gap_hist[j]),
            'censored_runs': int(censored_runs[:, j].sum()),
            'equal_batch_mean_stable_run': describe(run_stats[:, j, 1]),
            'equal_batch_mean_change_gap': describe(gap_stats[:, j, 1]),
            'equal_batch_max_stable_run': describe(run_stats[:, j, 4]),
        }
    for j, name in enumerate(JOINTS):
        result['joints'][name] = {'pooled_counts': list(map(int, joints[:, j].sum(axis=0))),
            'equal_batch_shares': {label: describe(joints[:, j, k]/steps)
                                   for k, label in enumerate(result['joint_order'])}}
    for a in range(8):
        result['a_exploratory'][f'a{a}'] = {
            'equal_batch_corr_step': describe(a_corr_step[:, a]),
            'conditional_pooled_counts': a_condition[:, a].sum(axis=0).tolist(),
            'equal_batch_mean_on_no_market_change': describe(a_no_market[:, a, 1]),
            'equal_batch_median_on_no_market_change': describe(a_no_market[:, a, 4])}
    np.savez_compressed(out/'aggregates.npz', groups=np.asarray(GROUPS), ids=ids,
                        counts=counts, partial_unknown=partial, runs=run_stats, gaps=gap_stats,
                        censored_runs=censored_runs, run_hist=run_hist, gap_hist=gap_hist,
                        joints=joints, a_corr_step=a_corr_step, a_no_market=a_no_market,
                        a_condition=a_condition, position_counts=position_counts)
    (out/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(f'H2 COMPLETE: {n} batches, {n*steps} pairs; elapsed {time.monotonic()-start:.1f}s', flush=True)
    return result


def figures(summary, data):
    """Five compact scientific figures from saved aggregates; never reads TRAIN."""
    import matplotlib.pyplot as plt

    result = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, names in zip(axes, [GROUPS[:8], GROUPS[8:16]]):
        items = [summary['groups'][name] for name in names]
        med = np.array([s['equal_batch_change_rate']['q50'] for s in items])*100
        low = np.array([s['equal_batch_change_rate']['q05'] for s in items])*100
        high = np.array([s['equal_batch_change_rate']['q95'] for s in items])*100
        ax.errorbar(range(len(names)), med, yerr=[med-low, high-med], fmt='o', capsize=4,
                    label='Equal-batch median, q05–q95')
        ax.scatter(range(len(names)), [s['pooled_change_rate']*100 for s in items],
                   marker='x', color='crimson', label='Pooled rate')
        ax.set_xticks(range(len(names)), names, rotation=45)
        ax.set_ylabel('Changed / finite-known transitions (%)')
        ax.set_ylim(-3, 103)
    axes[0].legend(fontsize=8)
    fig.suptitle('Feature updates: pooled rates and between-batch variation')
    fig.tight_layout()
    result.append(('change_rates', fig))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, key, label in zip(axes, ['run_hist', 'gap_hist'],
                              ['Unchanged-transition run length', 'Row-step gap between changes']):
        for j in range(8):
            hist = data[key][j]
            if hist.sum():
                tail = np.cumsum(hist[::-1])[::-1]/hist.sum()
                x = np.arange(len(hist))
                keep = (x > 0) & (tail > 0)
                ax.loglog(x[keep], tail[keep], label=GROUPS[j])
        ax.set_xlabel(label+' (row counts)')
        ax.set_ylabel('Pooled interval share ≥ x')
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle('Runs include boundary/unknown-censored intervals; gaps never cross unknowns')
    fig.tight_layout()
    result.append(('runs_gaps', fig))
    fig, ax = plt.subplots(figsize=(9, 4))
    joint = np.array([summary['joints'][name]['pooled_counts'][:4] for name in JOINTS])
    shares = joint/joint.sum(axis=1, keepdims=True)*100
    bottom = np.zeros(5)
    for k, label in enumerate(['Neither', 'i0 only', 'i1 only', 'Both']):
        ax.bar(JOINTS, shares[:, k], bottom=bottom, label=label)
        bottom += shares[:, k]
    ax.set_ylabel('Pooled share of jointly known transitions (%)')
    ax.set_title('Cross-instrument feature co-updates, not transaction counts')
    ax.legend(ncol=4, fontsize=9)
    fig.tight_layout()
    result.append(('co_updates', fig))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    items = [summary['a_exploratory'][f'a{i}']['equal_batch_corr_step'] for i in range(8)]
    med = np.array([s['q50'] for s in items])
    low, high = np.array([s['q05'] for s in items]), np.array([s['q95'] for s in items])
    axes[0].errorbar(range(8), med, yerr=[med-low, high-med], fmt='o', capsize=4)
    axes[0].axhline(0, color='gray', lw=1)
    axes[0].set_xticks(range(8), GROUPS[8:16])
    axes[0].set_ylabel('Within-batch Pearson(a, step_in_seq)')
    axes[0].set_title('Equal-batch median and q05–q95; exploratory')
    cond = data['a_condition'].sum(axis=0)
    for m, label in enumerate(['Market unchanged', 'Market changed']):
        denom = cond[:, m, :2].sum(axis=1)
        rate = np.divide(cond[:, m, 1], denom, out=np.full(8, np.nan), where=denom > 0)
        axes[1].bar(np.arange(8)+(m-.5)*.35, rate*100, width=.35, label=label)
    axes[1].set_xticks(range(8), GROUPS[8:16])
    axes[1].set_ylabel('Pooled a update rate (%)')
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    result.append(('a_exploratory', fig))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    pc = data['position_counts']
    centers = (np.arange(pc.shape[1])+.5)*20000/pc.shape[1]
    for ax, indices in zip(axes, [[16, 17, 18], list(range(8, 16))]):
        for j in indices:
            denom = pc[j, :, :2].sum(axis=1)
            rate = np.divide(pc[j, :, 1], denom, out=np.full(len(denom), np.nan), where=denom > 0)
            ax.plot(centers, rate*100, label=GROUPS[j])
        ax.set_xlabel('step_in_seq bin centre (row position)')
        ax.set_ylabel('Pooled update rate (%)')
        ax.legend(fontsize=8, ncol=2)
    fig.suptitle('Fixed 20 position bins: exploratory, no time units')
    fig.tight_layout()
    result.append(('step_position', fig))
    return result


if __name__ == '__main__':
    run()
