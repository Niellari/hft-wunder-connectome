"""TRAIN-only common/contrast/residual decomposition of Connectome p fields."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG = ROOT / 'participants/anabol/notebooks/configs/h6_normalized_price_decomposition.yaml'
INSTRUMENTS = (0, 1)
LAGS = (1, 4, 16)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def describe(values: list[float] | np.ndarray) -> dict:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {'n_sequences': 0, 'q05': None, 'median': None, 'q95': None}
    q = np.quantile(x, [0.05, 0.50, 0.95])
    return {'n_sequences': int(len(x)), 'q05': float(q[0]), 'median': float(q[1]), 'q95': float(q[2])}


def _row_mean(values: np.ndarray, valid: np.ndarray) -> float | None:
    x = values[valid]
    return float(np.mean(x, dtype=np.float64)) if len(x) else None


def sequence_metrics(x: np.ndarray, seq_ix: int, row_group: int) -> tuple[list[dict], dict]:
    """Return two instrument records; x is rows × 44 in documented p order."""
    records = []
    audit = {'seq_ix': seq_ix, 'row_group': row_group, 'instruments': []}
    nrows = x.shape[0]
    for inst in INSTRUMENTS:
        p = x[:, inst * 22:(inst + 1) * 22].astype(np.float64, copy=False)
        valid = np.isfinite(p).all(axis=1)
        b, a = p[:, :11], p[:, 11:]
        mu_b = np.mean(b, axis=1)
        mu_a = np.mean(a, axis=1)
        c = (mu_a + mu_b) / 2.0
        h = (mu_a - mu_b) / 2.0
        rb = b - mu_b[:, None]
        ra = a - mu_a[:, None]
        db = np.sqrt(np.mean(rb * rb, axis=1))
        da = np.sqrt(np.mean(ra * ra, axis=1))
        d = np.sqrt((np.sum(rb * rb, axis=1) + np.sum(ra * ra, axis=1)) / 22.0)
        row = {'seq_ix': seq_ix, 'row_group': row_group, 'instrument': f'i{inst}',
               'valid_rows': int(valid.sum()), 'invalid_rows': int((~valid).sum()),
               'zero_d_bid_rows': int(np.sum(valid & (db == 0))),
               'zero_d_ask_rows': int(np.sum(valid & (da == 0))),
               'zero_d_both_rows': int(np.sum(valid & (db == 0) & (da == 0))),
               'undefined_d_ratio_rows': int(np.sum(valid & (db == 0))),
               'mean_c': _row_mean(c, valid), 'sd_c': float(np.std(c[valid], ddof=0)) if valid.any() else None,
               'mean_h': _row_mean(h, valid), 'sd_h': float(np.std(h[valid], ddof=0)) if valid.any() else None,
               'mean_d_bid': _row_mean(db, valid), 'mean_d_ask': _row_mean(da, valid),
               'mean_d_residual': _row_mean(d, valid),
               'mean_d_ask_over_bid': _row_mean(da / np.where(db > 0, db, np.nan), valid & (db > 0))}
        shape_counts = {}
        for side, residual, scale in (('bid', rb, db), ('ask', ra, da)):
            shape_ok = valid & (scale > 0)
            if shape_ok.any():
                u = residual[shape_ok] / scale[shape_ok, None]
                skew = np.mean(u ** 3, axis=1)
                kurtosis = np.mean(u ** 4, axis=1)  # ordinary, not excess, kurtosis
                row[f'mean_standardized_{side}_skew'] = float(np.mean(skew))
                row[f'mean_standardized_{side}_kurtosis'] = float(np.mean(kurtosis))
            else:
                row[f'mean_standardized_{side}_skew'] = None
                row[f'mean_standardized_{side}_kurtosis'] = None
            shape_counts[f'{side}_positive_scale_rows'] = int(shape_ok.sum())
        for lag in LAGS:
            pairs = nrows - lag
            pair_valid = valid[:-lag] & valid[lag:]
            xp, xn = p[:-lag], p[lag:]
            delta = xn - xp
            delta_b, delta_a = delta[:, :11], delta[:, 11:]
            dc, dh = c[lag:] - c[:-lag], h[lag:] - h[:-lag]
            drb, dra = rb[lag:] - rb[:-lag], ra[lag:] - ra[:-lag]
            ec = 22.0 * dc * dc
            eh = 22.0 * dh * dh
            er_b = drb * drb
            er_a = dra * dra
            er = np.sum(er_b, axis=1) + np.sum(er_a, axis=1)
            direct = np.sum(delta * delta, axis=1)
            decomposed = ec + eh + er
            if pair_valid.any():
                err = np.abs(direct[pair_valid] - decomposed[pair_valid])
                scale_ref = np.maximum(direct[pair_valid], 1.0)
                max_abs_error = float(np.max(err))
                unit_floored_normalized_abs_error = float(np.max(err / scale_ref))
                if not np.allclose(direct[pair_valid], decomposed[pair_valid], rtol=1e-10, atol=1e-12):
                    raise AssertionError(f'energy identity failed seq={seq_ix}, instrument=i{inst}, lag={lag}')
                total = float(np.sum(direct[pair_valid], dtype=np.float64))
                components = [float(np.sum(ec[pair_valid], dtype=np.float64)),
                              float(np.sum(eh[pair_valid], dtype=np.float64)),
                              float(np.sum(er[pair_valid], dtype=np.float64))]
                shares = [v / total for v in components] if total > 0 else [None, None, None]
                zero_energy = int(np.sum(direct[pair_valid] == 0))
                residual_field = np.concatenate([np.sum(er_b[pair_valid], axis=0, dtype=np.float64),
                                                np.sum(er_a[pair_valid], axis=0, dtype=np.float64)])
                rtotal = float(np.sum(residual_field))
                field_shares = (residual_field / rtotal).tolist() if rtotal > 0 else [None] * 22
            else:
                total, components, shares, zero_energy = 0.0, [0.0, 0.0, 0.0], [None, None, None], 0
                max_abs_error = unit_floored_normalized_abs_error = 0.0
                field_shares = [None] * 22
            row.update({f'lag{lag}_possible_pairs': int(pairs),
                        f'lag{lag}_valid_pairs': int(pair_valid.sum()),
                        f'lag{lag}_invalid_pairs': int(pairs - pair_valid.sum()),
                        f'lag{lag}_zero_energy_pairs': zero_energy,
                        f'lag{lag}_total_energy': total,
                        f'lag{lag}_common_energy': components[0],
                        f'lag{lag}_contrast_energy': components[1],
                        f'lag{lag}_residual_energy': components[2],
                        f'lag{lag}_share_common': shares[0],
                        f'lag{lag}_share_contrast': shares[1],
                        f'lag{lag}_share_residual': shares[2],
                        f'lag{lag}_identity_max_abs_error': max_abs_error,
                        f'lag{lag}_identity_max_unit_floored_normalized_abs_error': unit_floored_normalized_abs_error})
            if lag == 1:
                for j, value in enumerate(field_shares[:11]):
                    row[f'lag1_residual_share_bid_p{j}'] = value
                for j, value in enumerate(field_shares[11:]):
                    row[f'lag1_residual_share_ask_p{j}'] = value
            if lag == 1:
                audit['instruments'].append({'instrument': f'i{inst}',
                    'lag1_valid_pairs': int(pair_valid.sum()),
                    'lag1_identity_max_abs_error': max_abs_error,
                    'shape_counts': shape_counts})
        records.append(row)
    return records, audit


def run(config_path: Path = DEFAULT_CONFIG) -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text())
    var = cfg['data']['train_env_var']
    if not os.environ.get(var):
        raise RuntimeError(f'{var} must point to the approved TRAIN parquet')
    source = Path(os.environ[var]).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    output = ROOT / cfg['output']['directory']
    if output.exists():
        raise FileExistsError(f'refusing to overwrite H6 output: {output}')
    start_stat = source.stat()
    started = datetime.now(timezone.utc).isoformat()
    start_time = time.monotonic()
    source_hash = sha256(source)
    pf = pq.ParquetFile(source)
    nseq = int(cfg['experiment']['expected_sequences'])
    rows = int(cfg['experiment']['rows_per_sequence'])
    if pf.num_row_groups != nseq or pf.metadata.num_rows != nseq * rows:
        raise AssertionError(f'unexpected TRAIN dimensions: {pf.num_row_groups} row groups, {pf.metadata.num_rows} rows')
    fields = [f'i{i}_p{j}' for i in (0, 1) for j in range(22)]
    names = pf.schema_arrow.names
    required = ['seq_ix', 'step_in_seq', *fields]
    if any(name not in names for name in required):
        raise AssertionError('TRAIN is missing required sequence or p fields')
    for name in fields:
        if pf.schema_arrow.field(name).type != pa.float32():
            raise AssertionError(f'{name} is not float32')
    if pf.schema_arrow.field('seq_ix').type != pa.int32() or pf.schema_arrow.field('step_in_seq').type != pa.int32():
        raise AssertionError('unexpected sequence index/step schema')
    records, sequence_ids = [], []
    for group in range(nseq):
        tab = pf.read_row_group(group, columns=required)
        if tab.num_rows != rows:
            raise AssertionError(f'row group {group} has {tab.num_rows} rows')
        seq = tab['seq_ix'].to_numpy(zero_copy_only=False)
        steps = tab['step_in_seq'].to_numpy(zero_copy_only=False)
        if not np.all(seq == seq[0]) or not np.array_equal(steps, np.arange(rows, dtype=np.int32)):
            raise AssertionError(f'bad seq_ix or row ordering in row group {group}')
        sequence_id = int(seq[0])
        sequence_ids.append(sequence_id)
        x = np.stack([tab[name].to_numpy(zero_copy_only=False) for name in fields], axis=1)
        if x.shape != (rows, 44) or x.dtype != np.float32:
            raise AssertionError(f'unexpected p matrix shape/dtype at row group {group}: {x.shape}/{x.dtype}')
        group_records, audit = sequence_metrics(x, sequence_id, group)
        records.extend(group_records)
        if (group + 1) % 500 == 0 or group + 1 == nseq:
            print(f'H6 TRAIN scan: {group + 1}/{nseq} sequences', flush=True)
    if len(set(sequence_ids)) != nseq:
        raise AssertionError('seq_ix values are not unique across row groups')
    end_stat = source.stat()
    end_hash = sha256(source)
    if (start_stat.st_size, start_stat.st_mtime_ns, source_hash) != (end_stat.st_size, end_stat.st_mtime_ns, end_hash):
        raise AssertionError('TRAIN source changed during the scan')
    if cfg['data'].get('expected_sha256') and source_hash != cfg['data']['expected_sha256']:
        raise AssertionError('TRAIN SHA256 differs from approved source fingerprint')
    output.mkdir(parents=True, exist_ok=False)
    csv_path = output / 'sequence_metrics.csv'
    with csv_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    elapsed = time.monotonic() - start_time
    result = {'status': 'COMPLETE', 'started_utc': started,
        'finished_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': elapsed,
        'runtime': {'python': sys.version.split()[0], 'numpy': np.__version__,
                    'pyarrow': pa.__version__, 'pyyaml': yaml.__version__},
        'source': {'path_env_var': var, 'sha256': source_hash,
                   'size_bytes': end_stat.st_size, 'mtime_ns': end_stat.st_mtime_ns,
                   'row_groups': pf.num_row_groups, 'rows': pf.metadata.num_rows,
                   'rows_per_sequence': rows, 'selected_p_fields': fields,
                   'targets_read': False, 'other_feature_families_read': False},
        'sequence_ids_unique': True, 'output_sequence_rows': len(records),
        'metrics': {}, 'accounting': {'invalid_rows': {}, 'invalid_pairs': {},
                    'zero_energy_pairs': {}, 'zero_scale_rows': {}, 'energy_identity': {}}}
    for inst in (0, 1):
        subset = [r for r in records if r['instrument'] == f'i{inst}']
        metric_names = ['mean_c', 'sd_c', 'mean_h', 'sd_h', 'mean_d_bid', 'mean_d_ask',
                        'mean_d_residual', 'mean_d_ask_over_bid',
                        'mean_standardized_bid_skew', 'mean_standardized_bid_kurtosis',
                        'mean_standardized_ask_skew', 'mean_standardized_ask_kurtosis']
        result['metrics'][f'i{inst}'] = {'sequence_level': {name: describe([r[name] for r in subset]) for name in metric_names},
            'lag_energy': {},
            'lag1_residual_field_shares': {side: [describe([r[f'lag1_residual_share_{side}_p{j}'] for r in subset]) for j in range(11)]
                                           for side in ('bid', 'ask')}}
        result['accounting']['invalid_rows'][f'i{inst}'] = sum(r['invalid_rows'] for r in subset)
        result['accounting']['zero_scale_rows'][f'i{inst}'] = {'bid': sum(r['zero_d_bid_rows'] for r in subset),
            'ask': sum(r['zero_d_ask_rows'] for r in subset), 'both': sum(r['zero_d_both_rows'] for r in subset)}
        for lag in LAGS:
            lkey = str(lag)
            entry = {'possible_pairs': sum(r[f'lag{lag}_possible_pairs'] for r in subset),
                'valid_pairs': sum(r[f'lag{lag}_valid_pairs'] for r in subset),
                'invalid_pairs': sum(r[f'lag{lag}_invalid_pairs'] for r in subset),
                'zero_energy_pairs': sum(r[f'lag{lag}_zero_energy_pairs'] for r in subset),
                'sequences_with_defined_share': sum(r[f'lag{lag}_share_common'] is not None for r in subset),
                'component_energy_sums': {part: sum(r[f'lag{lag}_{part}_energy'] for r in subset)
                    for part in ('common', 'contrast', 'residual')},
                'sequence_balanced_share': {part: describe([r[f'lag{lag}_share_{part}'] for r in subset])
                    for part in ('common', 'contrast', 'residual')},
                'sequence_total_energy': describe([r[f'lag{lag}_total_energy'] for r in subset]),
                'identity_max_abs_error': max((r[f'lag{lag}_identity_max_abs_error'] for r in subset), default=0.0),
                'identity_max_unit_floored_normalized_abs_error': max((r[f'lag{lag}_identity_max_unit_floored_normalized_abs_error'] for r in subset), default=0.0)}
            result['metrics'][f'i{inst}']['lag_energy'][lkey] = entry
            result['accounting']['invalid_pairs'][f'i{inst}_lag{lag}'] = entry['invalid_pairs']
            result['accounting']['zero_energy_pairs'][f'i{inst}_lag{lag}'] = entry['zero_energy_pairs']
            result['accounting']['energy_identity'][f'i{inst}_lag{lag}'] = {
                'max_abs_error': entry['identity_max_abs_error'],
                'unit_floored_normalized_abs_error': entry['identity_max_unit_floored_normalized_abs_error']}
    summary_path = output / 'summary.json'
    code_hash = sha256(Path(__file__).resolve())
    config_hash = sha256(Path(config_path).resolve())
    provenance = {'code_sha256': code_hash, 'config_sha256': config_hash}
    result['provenance'] = provenance
    summary_path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': result['status'], 'source': result['source'],
                      'elapsed_seconds': elapsed, 'output': str(output),
                      'provenance': provenance}, indent=2))
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    run(args.config)
