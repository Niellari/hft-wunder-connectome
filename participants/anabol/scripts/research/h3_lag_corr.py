"""H3: within-batch lag correlations. Tau is a tick offset, not clock time."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[4]
CONFIG = ROOT / 'participants/anabol/notebooks/configs/h3_lag_corr.yaml'
FAMILIES = ('p', 'v', 'dp', 'dv')
FEATURES = [f'i{i}_{f}{j}' for i in (0, 1) for f in FAMILIES
            for j in range(22 if f in ('p', 'v') else 4)] + [f'a{j}' for j in range(8)]


def tau_grids(cfg):
    dense = int(cfg['tau']['dense'])
    extra = [int(v) for v in cfg['tau']['extra']]
    auto = np.array(sorted(set(range(dense + 1)) | set(extra)), dtype=np.int32)
    signed = sorted(set(range(-dense, dense + 1)) | {sign * v for v in extra for sign in (-1, 1)})
    return auto, np.array(signed, dtype=np.int32)


def level_taus(cfg):
    """Uniform level-autocorrelation grid. Step 2 from 1 does not land on 500."""
    block = cfg['tau']['levels']
    start, stop, step = int(block['start']), int(block['stop']), int(block['step'])
    grid = set(range(start, stop + 1, step))
    grid.add(0)
    return np.array(sorted(grid), dtype=np.int32)


def _fft_len(n):
    return 1 << (2 * n - 1).bit_length()


def overlap_autocorr(x, taus):
    """Pearson of x[t] and x[t+tau] on the overlap. x is (n, features)."""
    taus = np.asarray(taus, dtype=np.int64)
    n, width = x.shape
    c1 = np.empty((n + 1, width))
    c2 = np.empty((n + 1, width))
    c1[0] = 0
    c2[0] = 0
    np.cumsum(x, axis=0, out=c1[1:])
    np.cumsum(x * x, axis=0, out=c2[1:])
    nfft = _fft_len(n)
    spec = np.fft.rfft(x, n=nfft, axis=0)
    products = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=0)
    nov = n - taus
    finite = np.isfinite(x).all(axis=0)
    return _corr_from_sums(
        nov, c1[nov], c1[n] - c1[taus], c2[nov], c2[n] - c2[taus], products[taus], finite)


def overlap_cross(a, b, taus):
    """Pearson of a[t] and b[t+tau]. Negative tau puts b earlier than a."""
    taus = np.asarray(taus, dtype=np.int64)
    n = a.shape[0]
    c1a, c2a = _prefix(a)
    c1b, c2b = _prefix(b)
    nfft = _fft_len(n)
    spec_a = np.fft.rfft(a, nfft)
    spec_b = np.fft.rfft(b, nfft)
    cross = np.fft.irfft(spec_a * np.conj(spec_b), nfft)
    pos = taus >= 0
    k = np.abs(taus)
    nov = n - k
    idx = np.where(pos, (nfft - taus) % nfft, k)
    sum_a = np.where(pos, c1a[nov], c1a[n] - c1a[k])
    sum_b = np.where(pos, c1b[n] - c1b[np.where(pos, taus, 0)], c1b[nov])
    sum_a2 = np.where(pos, c2a[nov], c2a[n] - c2a[k])
    sum_b2 = np.where(pos, c2b[n] - c2b[np.where(pos, taus, 0)], c2b[nov])
    finite = np.array([np.isfinite(a).all() and np.isfinite(b).all()])
    return _corr_from_sums(nov, sum_a, sum_b, sum_a2, sum_b2, cross[idx], finite)


def biased_autocorr(x, taus):
    """Lag coefficient with one batch mean and one batch variance."""
    taus = np.asarray(taus, dtype=np.int64)
    n, width = x.shape
    center = x - np.nanmean(x, axis=0)
    var = np.nansum(center * center, axis=0) / n
    nfft = _fft_len(n)
    spec = np.fft.rfft(np.nan_to_num(center), n=nfft, axis=0)
    products = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=0)
    finite = np.isfinite(x).all(axis=0) & (var > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        corr = products[taus] / ((n - taus)[:, None] * var)
    corr[:, ~finite] = np.nan
    return corr


def biased_cross(a, b, taus):
    n = a.shape[0]
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return np.full(len(taus), np.nan)
    a0 = a - a.mean()
    b0 = b - b.mean()
    var_a = np.dot(a0, a0) / n
    var_b = np.dot(b0, b0) / n
    if var_a <= 0 or var_b <= 0:
        return np.full(len(taus), np.nan)
    nfft = _fft_len(n)
    cross = np.fft.irfft(np.fft.rfft(a0, nfft) * np.conj(np.fft.rfft(b0, nfft)), nfft)
    out = np.empty(len(taus))
    scale = np.sqrt(var_a * var_b)
    for i, tau in enumerate(taus):
        tau = int(tau)
        k = abs(tau)
        prod = cross[(nfft - tau) % nfft] if tau >= 0 else cross[k]
        out[i] = prod / ((n - k) * scale)
    return out


def _prefix(values):
    n = values.shape[0]
    c1 = np.zeros(n + 1)
    c2 = np.zeros(n + 1)
    c1[1:] = np.cumsum(values)
    c2[1:] = np.cumsum(values * values)
    return c1, c2


def _corr_from_sums(nov, sum_a, sum_b, sum_a2, sum_b2, sum_ab, finite):
    nov = np.asarray(nov, dtype=np.float64)
    while nov.ndim < np.asarray(sum_ab).ndim:
        nov = nov[..., None]
    mean_a = sum_a / nov
    mean_b = sum_b / nov
    var_a = sum_a2 - nov * mean_a * mean_a
    var_b = sum_b2 - nov * mean_b * mean_b
    cov = sum_ab - nov * mean_a * mean_b
    ok = np.asarray(finite) & (var_a > 0) & (var_b > 0)
    corr = np.divide(cov, np.sqrt(var_a * var_b), out=np.full(cov.shape, np.nan), where=ok)
    np.clip(corr, -1, 1, out=corr)
    corr[~ok] = np.nan
    return corr


def _check_formulas():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    x[0, 2] = 1
    x[:, 2] = 1
    taus = np.array([0, 1, 5, 20], dtype=np.int32)
    got = overlap_autocorr(x, taus)
    assert not np.isfinite(got[:, 2]).any()
    for i, tau in enumerate(taus):
        for j in range(2):
            ref = np.corrcoef(x[:200 - tau, j], x[tau:, j])[0, 1]
            if abs(got[i, j] - ref) > 1e-8:
                raise AssertionError(f'autocorr tau={tau} col={j}: {got[i, j]} != {ref}')
        if abs(got[i, 0] - 1) > 1e-8 and tau == 0:
            raise AssertionError(got[0, 0])
    signed = np.array([-7, -1, 0, 1, 5], dtype=np.int32)
    cross = overlap_cross(x[:, 0], x[:, 1], signed)
    for tau, value in zip(signed, cross):
        k = abs(int(tau))
        left = x[k:, 0] if tau < 0 else x[:200 - k, 0]
        right = x[:200 - k, 1] if tau < 0 else x[k:, 1]
        ref = np.corrcoef(left, right)[0, 1]
        if abs(value - ref) > 1e-8:
            raise AssertionError(f'cross tau={tau}: {value} != {ref}')


def _batch_frame(pf, index, names):
    table = pf.read_row_group(index, columns=names)
    columns = [np.asarray(table.column(name).to_numpy(zero_copy_only=False), dtype=np.float64)
               for name in names]
    return np.column_stack(columns)


def _scores(frame, level_tau, delta_tau, target_tau, method):
    levels, targets = frame[:, :-2], frame[:, -2:]
    deltas = np.diff(levels, axis=0)
    delta_y = np.diff(targets, axis=0)
    if method == 'pearson_overlap':
        auto_x = overlap_autocorr(levels, level_tau)
        auto_d = overlap_autocorr(deltas, delta_tau)
        cross_y = overlap_cross(targets[:, 0], targets[:, 1], target_tau)
        cross_d = overlap_cross(delta_y[:, 0], delta_y[:, 1], target_tau)
    else:
        auto_x = biased_autocorr(levels, level_tau)
        auto_d = biased_autocorr(deltas, delta_tau)
        cross_y = biased_cross(targets[:, 0], targets[:, 1], target_tau)
        cross_d = biased_cross(delta_y[:, 0], delta_y[:, 1], target_tau)
    return auto_x, auto_d, cross_y, cross_d


def _check_batch(frame, auto_tau, target_tau):
    if frame.shape != (20000, 114):
        raise AssertionError(frame.shape)
    levels = frame[:, :-2]
    deltas = np.diff(levels, axis=0)
    if deltas.shape[0] != 19999:
        raise AssertionError(deltas.shape)
    got = overlap_autocorr(levels, np.array([0, 1, 10], dtype=np.int32))
    finite = np.isfinite(got[0])
    if finite.any() and np.max(np.abs(got[0, finite] - 1)) > 1e-6:
        raise AssertionError(np.max(np.abs(got[0, finite] - 1)))
    if np.nanmax(np.abs(got)) > 1 + 1e-6:
        raise AssertionError('autocorr outside [-1, 1]')
    column = int(np.flatnonzero(finite)[0])
    for tau in (1, 10, int(auto_tau[-1])):
        ref = np.corrcoef(levels[:20000 - tau, column], levels[tau:, column])[0, 1]
        calc = overlap_autocorr(levels[:, column:column + 1], np.array([tau]))[0, 0]
        if abs(calc - ref) > 1e-6:
            raise AssertionError(f'batch autocorr tau={tau}: {calc} != {ref}')
    y0, y1 = frame[:, -2], frame[:, -1]
    for tau in (int(target_tau[0]), 0, int(target_tau[-1])):
        k = abs(tau)
        left = y0[k:] if tau < 0 else y0[:20000 - k]
        right = y1[:20000 - k] if tau < 0 else y1[k:]
        ref = np.corrcoef(left, right)[0, 1]
        calc = overlap_cross(y0, y1, np.array([tau]))[0]
        if np.isfinite(ref) and abs(calc - ref) > 1e-6:
            raise AssertionError(f'batch target tau={tau}: {calc} != {ref}')


def run(config_path=CONFIG):
    _check_formulas()
    cfg = yaml.safe_load(Path(config_path).read_text())
    override = os.environ.get(cfg['data']['environment_override'])
    path = Path(override or ROOT / cfg['data']['train_path'])
    with path.open('rb') as handle:
        assert handle.read(4) == b'PAR1'
        handle.seek(-4, 2)
        assert handle.read(4) == b'PAR1'
    rows = int(cfg['experiment']['rows_per_batch'])
    n_batches = int(cfg['experiment']['expected_batches'])
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    if names != ['seq_ix', 'step_in_seq', 'need_prediction', *FEATURES, 't0', 't1']:
        raise AssertionError('unexpected TRAIN schema')
    if pf.num_row_groups != n_batches or pf.metadata.num_rows != rows * n_batches:
        raise AssertionError(f'{pf.num_row_groups} groups, {pf.metadata.num_rows} rows')
    auto_tau, target_tau = tau_grids(cfg)
    level_tau = level_taus(cfg)
    columns = FEATURES + ['t0', 't1']
    _check_batch(_batch_frame(pf, 0, columns), auto_tau, target_tau)

    probe = int(cfg['experiment']['benchmark_batches'])
    read_time = 0.0
    score_time = 0.0
    for index in range(probe):
        tick = time.perf_counter()
        frame = _batch_frame(pf, index, columns)
        read_time += time.perf_counter() - tick
        tick = time.perf_counter()
        _scores(frame, level_tau, auto_tau, target_tau, 'pearson_overlap')
        score_time += time.perf_counter() - tick
    projected = score_time / probe * n_batches / 60
    limit = float(cfg['experiment']['benchmark_limit_minutes'])
    method = 'pearson_overlap' if projected <= limit else 'fft_batch_variance'
    print(
        f'benchmark_batches={probe} read_s={read_time:.1f} score_s={score_time:.1f} '
        f'projected_score_min={projected:.1f} method={method}',
        flush=True,
    )

    auto_x = np.empty((n_batches, len(level_tau), 112), dtype=np.float32)
    auto_d = np.empty((n_batches, len(auto_tau), 112), dtype=np.float32)
    cross_y = np.empty((n_batches, len(target_tau)), dtype=np.float32)
    cross_d = np.empty_like(cross_y)
    every = int(cfg['experiment']['progress_every'])
    t0 = time.perf_counter()
    for index in range(n_batches):
        frame = _batch_frame(pf, index, columns)
        ax, ad, cy, cd = _scores(frame, level_tau, auto_tau, target_tau, method)
        auto_x[index] = ax
        auto_d[index] = ad
        cross_y[index] = cy
        cross_d[index] = cd
        if (index + 1) % every == 0 or index + 1 == n_batches:
            spent = time.perf_counter() - t0
            print(f'{index + 1}/{n_batches} elapsed_s={spent:.1f}', flush=True)

    out = ROOT / cfg['output']['path']
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name('H3_lag_corr.partial.npz')
    np.savez(
        partial,
        features=np.asarray(FEATURES),
        tau_autocorr=auto_tau,
        tau_autocorr_levels=level_tau,
        tau_target=target_tau,
        autocorr_levels=np.nanmedian(auto_x, axis=0),
        autocorr_deltas=np.nanmedian(auto_d, axis=0),
        n_finite_autocorr_levels=np.isfinite(auto_x).sum(axis=0).astype(np.int32),
        n_finite_autocorr_deltas=np.isfinite(auto_d).sum(axis=0).astype(np.int32),
        target_levels=np.nanmedian(cross_y, axis=0),
        target_deltas=np.nanmedian(cross_d, axis=0),
        n_finite_target_levels=np.isfinite(cross_y).sum(axis=0).astype(np.int32),
        n_finite_target_deltas=np.isfinite(cross_d).sum(axis=0).astype(np.int32),
        method=np.asarray(method),
        n_batches=np.int32(n_batches),
        rows_per_batch=np.int32(rows),
    )
    partial.replace(out)
    print('saved', out, flush=True)
    return out


def refresh_levels(config_path=CONFIG):
    """Recompute only level autocorrelation on the uniform grid. Keep the other series."""
    cfg = yaml.safe_load(Path(config_path).read_text())
    override = os.environ.get(cfg['data']['environment_override'])
    path = Path(override or ROOT / cfg['data']['train_path'])
    with path.open('rb') as handle:
        assert handle.read(4) == b'PAR1'
        handle.seek(-4, 2)
        assert handle.read(4) == b'PAR1'
    rows = int(cfg['experiment']['rows_per_batch'])
    n_batches = int(cfg['experiment']['expected_batches'])
    pf = pq.ParquetFile(path)
    if pf.num_row_groups != n_batches or pf.metadata.num_rows != rows * n_batches:
        raise AssertionError(f'{pf.num_row_groups} groups, {pf.metadata.num_rows} rows')
    taus = level_taus(cfg)
    out = ROOT / cfg['output']['path']
    old = np.load(out)
    method = str(old['method'])
    if old['autocorr_deltas'].shape[0] != len(tau_grids(cfg)[0]):
        raise AssertionError('delta grid no longer matches the saved archive')
    store = np.empty((n_batches, len(taus), 112), dtype=np.float32)
    every = int(cfg['experiment']['progress_every'])
    started = time.perf_counter()
    for index in range(n_batches):
        frame = _batch_frame(pf, index, FEATURES)
        if frame.shape != (rows, 112):
            raise AssertionError(frame.shape)
        if method == 'pearson_overlap':
            store[index] = overlap_autocorr(frame, taus)
        else:
            store[index] = biased_autocorr(frame, taus)
        if (index + 1) % every == 0 or index + 1 == n_batches:
            print(f'{index + 1}/{n_batches} elapsed_s={time.perf_counter() - started:.1f}', flush=True)
    payload = {key: old[key] for key in old.files}
    payload['tau_autocorr_levels'] = taus
    payload['autocorr_levels'] = np.nanmedian(store, axis=0)
    payload['n_finite_autocorr_levels'] = np.isfinite(store).sum(axis=0).astype(np.int32)
    partial = out.with_name('H3_lag_corr.partial.npz')
    np.savez(partial, **payload)
    partial.replace(out)
    print('saved', out, 'level_taus', len(taus), flush=True)
    return out


if __name__ == '__main__':
    run()
