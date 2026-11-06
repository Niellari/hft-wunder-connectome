"""Resumable external-validation study for ONNX + frozen XGBoost models.

The script has four idempotent stages: ``mask``, ``onnx``, ``boost`` and
``finalize``.  A batch is one complete seq_ix (20,000 ordered rows).  Large
per-row checkpoints stay below participants/nikita/data/outputs and are not
placed in the compact result archive.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import socket
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "participants/nikita/data/outputs/joint_inference_study"
CACHE = OUT / "local_cache"
RAW_COLUMNS = [
    f"i{i}_{group}{j}"
    for i in range(2)
    for group, count in (("p", 22), ("v", 22), ("dp", 4), ("dv", 4))
    for j in range(count)
] + [f"a{i}" for i in range(8)]
WARMUP = 99
SEED = 20261105

A_MODEL = OUT.parent / "boosting_potential_study/weighted_capacity_train3/model_multioutput.json"
A_PRED = OUT.parent / "boosting_potential_study/weighted_capacity_train3/validation_predictions.npz"
B_DIR = ROOT / ".worktrees/boosting-optuna-search/outputs/feature_ab_36_combo_b252"
B_MODEL = B_DIR / "xgboost_train_3/model_multioutput.json"
B_METRICS = B_DIR / "xgboost_train_3/metrics.json"
B_PARAMS = B_DIR / "parameters_train_3.json"
ONNX_MODEL = ROOT / "data/baseline/baseline.onnx"


def dump_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row}) if rows else ["status"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value: int, label: str = "split") -> bytes:
    return hashlib.blake2b(f"{SEED}:{label}:{value}".encode(), digest_size=16).digest()


def parquet_identity(path: Path) -> dict:
    stat = path.stat()
    pf = pq.ParquetFile(path)
    return {
        "path": str(path.resolve()),
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "rows": pf.metadata.num_rows,
        "row_groups": pf.metadata.num_row_groups,
        "schema": str(pf.schema_arrow),
    }


def validate_sources(valid: Path, mask: Path) -> tuple[pq.ParquetFile, pq.ParquetFile]:
    vf, mf = pq.ParquetFile(valid), pq.ParquetFile(mask)
    if vf.metadata.num_rows != mf.metadata.num_rows or vf.metadata.num_row_groups != mf.metadata.num_row_groups:
        raise RuntimeError("validation and mask dimensions differ")
    required = {"seq_ix", "step_in_seq", "need_prediction", "is_scored", "t0", "t1", *RAW_COLUMNS}
    missing = required - set(vf.schema_arrow.names)
    if missing:
        raise RuntimeError(f"validation columns missing: {sorted(missing)}")
    if set(mf.schema_arrow.names) != {"seq_ix", "step_in_seq", "is_scored"}:
        raise RuntimeError("unexpected mask schema")
    return vf, mf


def read_batch(vf: pq.ParquetFile, mf: pq.ParquetFile, row_group: int) -> dict[str, np.ndarray]:
    columns = ["seq_ix", "step_in_seq", "need_prediction", "is_scored", *RAW_COLUMNS, "t0", "t1"]
    table = vf.read_row_group(row_group, columns=columns, use_threads=False)
    mask = mf.read_row_group(row_group, columns=["seq_ix", "step_in_seq", "is_scored"], use_threads=False)
    seq = table["seq_ix"].to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    step = table["step_in_seq"].to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    scored = table["is_scored"].to_numpy(zero_copy_only=False).astype(bool, copy=False)
    if len(seq) != 20_000 or np.any(seq != seq[0]) or not np.array_equal(step, np.arange(20_000, dtype=np.int32)):
        raise RuntimeError(f"row group {row_group} is not one ordered 20,000-row batch")
    if not np.array_equal(seq, mask["seq_ix"].to_numpy()) or not np.array_equal(step, mask["step_in_seq"].to_numpy()):
        raise RuntimeError(f"mask keys differ in row group {row_group}")
    if not np.array_equal(scored, mask["is_scored"].to_numpy()):
        raise RuntimeError(f"is_scored differs in row group {row_group}")
    need = table["need_prediction"].to_numpy(zero_copy_only=False).astype(bool, copy=False)
    if not np.array_equal(need, step >= WARMUP):
        raise RuntimeError(f"need_prediction contract differs in row group {row_group}")
    raw = np.column_stack([table[name].to_numpy(zero_copy_only=False) for name in RAW_COLUMNS]).astype(np.float32)
    target = np.column_stack([table["t0"].to_numpy(), table["t1"].to_numpy()]).astype(np.float32)
    if not np.isfinite(raw).all() or not np.isfinite(target).all():
        raise RuntimeError(f"non-finite data in row group {row_group}")
    return {"seq": seq, "step": step, "need": need, "scored": scored, "raw": raw, "target": target}


def mask_stage(valid: Path, mask: Path) -> None:
    vf, mf = validate_sources(valid, mask)
    scored_by_quarter = np.zeros(4, np.int64)
    per_seq = []
    ids = []
    total_scored = total_need = 0
    for rg in range(vf.metadata.num_row_groups):
        table = vf.read_row_group(rg, columns=["seq_ix", "step_in_seq", "need_prediction", "is_scored"], use_threads=False)
        external = mf.read_row_group(rg, columns=["seq_ix", "step_in_seq", "is_scored"], use_threads=False)
        seq = table["seq_ix"].to_numpy(); step = table["step_in_seq"].to_numpy()
        need = table["need_prediction"].to_numpy(); scored = table["is_scored"].to_numpy()
        if len(seq) != 20_000 or np.any(seq != seq[0]) or not np.array_equal(step, np.arange(20_000)):
            raise RuntimeError(f"row group {rg} is not one ordered batch")
        if not np.array_equal(seq, external["seq_ix"].to_numpy()) or not np.array_equal(step, external["step_in_seq"].to_numpy()):
            raise RuntimeError(f"mask keys differ in row group {rg}")
        if not np.array_equal(scored, external["is_scored"].to_numpy()):
            raise RuntimeError(f"mask values differ in row group {rg}")
        if not np.array_equal(need, step >= WARMUP):
            raise RuntimeError(f"need_prediction contract differs in row group {rg}")
        ids.append(int(seq[0]))
        take = need & scored
        total_scored += int(take.sum())
        total_need += int(need.sum())
        per_seq.append(int(take.sum()))
        for quarter in range(4):
            scored_by_quarter[quarter] += int(take[quarter * 5000 : (quarter + 1) * 5000].sum())
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate seq_ix values")
    summary = {
        "status": "verified",
        "valid": parquet_identity(valid),
        "mask": parquet_identity(mask),
        "sequences": len(ids),
        "rows": vf.metadata.num_rows,
        "need_prediction_rows": total_need,
        "scored_rows": total_scored,
        "scored_share_all_rows": total_scored / vf.metadata.num_rows,
        "scored_share_required_rows": total_scored / total_need,
        "scored_by_step_quarter": scored_by_quarter.tolist(),
        "scored_per_sequence": {
            "min": int(np.min(per_seq)), "q25": float(np.quantile(per_seq, .25)),
            "median": float(np.median(per_seq)), "q75": float(np.quantile(per_seq, .75)),
            "max": int(np.max(per_seq)),
        },
        "observable_characteristics": "computed from causal router fields during finalize",
        "contract": "need_prediction == step_in_seq >= 99; scoring == need_prediction & is_scored",
        "test_limitation": "is_scored is hidden on test and is never a router input",
    }
    dump_json(OUT / "mask_audit.json", summary)
    dump_json(OUT / "sequence_ids.json", ids)
    print(json.dumps({"stage": "mask", "sequences": len(ids), "scored": total_scored, "share": summary["scored_share_required_rows"]}))


def router_features(raw: np.ndarray, onnx: np.ndarray) -> tuple[np.ndarray, list[str]]:
    pos = {name: ix for ix, name in enumerate(RAW_COLUMNS)}
    change = np.abs(np.diff(raw, axis=0, prepend=raw[:1])) > 0
    i0_price = np.asarray([pos[f"i0_p{i}"] for i in range(22)])
    i0_trade = np.asarray([pos[f"i0_{kind}{i}"] for kind in ("dp", "dv") for i in range(4)])
    i1 = np.asarray([ix for ix, name in enumerate(RAW_COLUMNS) if name.startswith("i1_")])
    median = np.median(raw[:, i0_price], axis=1)
    d = np.abs(np.diff(median, prepend=median[:1]))
    cumulative = np.r_[0.0, np.cumsum(d, dtype=np.float64)]
    path32 = np.zeros(len(raw), np.float32)
    path32[31:] = (cumulative[32:] - cumulative[:-32]).astype(np.float32)
    move32 = np.zeros(len(raw), np.float32)
    move32[32:] = np.abs(median[32:] - median[:-32])
    efficiency = move32 / np.maximum(path32, 1e-6)
    result = np.column_stack([
        np.mean(np.abs(onnx), axis=1),
        np.abs(onnx[:, 0] - onnx[:, 1]),
        np.abs(onnx[:, 0] + onnx[:, 1]),
        change[:, i0_price].mean(axis=1),
        change[:, i0_trade].mean(axis=1),
        change[:, i1].mean(axis=1),
        move32,
        efficiency,
    ]).astype(np.float32)
    names = ["onnx_abs_mean", "onnx_target_gap", "onnx_sum_abs", "i0_price_activity",
             "i0_trade_activity", "i1_update_share", "i0_move_abs_32", "i0_efficiency_32"]
    return result, names


def onnx_stage(valid: Path, mask: Path, limit: int | None = None) -> None:
    import onnxruntime as ort

    vf, mf = validate_sources(valid, mask)
    target = CACHE / "onnx"
    target.mkdir(parents=True, exist_ok=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.use_per_session_threads = True
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    session = ort.InferenceSession(str(ONNX_MODEL), sess_options=options, providers=["CPUExecutionProvider"])
    rows = []
    total = min(vf.metadata.num_row_groups, limit or vf.metadata.num_row_groups)
    started_all = time.perf_counter()
    for rg in range(total):
        batch = read_batch(vf, mf, rg)
        sid = int(batch["seq"][0])
        path = target / f"seq_{sid}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if int(saved["seq_ix"][0]) == sid and saved["prediction"].shape == (19901, 2):
                    rows.append({"seq_ix": sid, "status": "reused", "seconds": float(saved["seconds"])})
                    continue
        h0 = np.zeros((1, 1, 128), np.float32)
        h1 = np.zeros((1, 1, 128), np.float32)
        prediction = np.empty((20_000, 2), np.float32)
        started = time.perf_counter()
        for ix, state in enumerate(batch["raw"]):
            value, h0, h1 = session.run(None, {"features": state.reshape(1, 1, 112), "hidden_0": h0, "hidden_1": h1})
            prediction[ix] = value[0, 0]
        seconds = time.perf_counter() - started
        route, route_names = router_features(batch["raw"], prediction)
        take = batch["need"]
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, seq_ix=batch["seq"][take], step_in_seq=batch["step"][take],
                            is_scored=batch["scored"][take], targets=batch["target"][take],
                            prediction=prediction[take], router=route[take],
                            router_names=np.asarray(route_names), seconds=np.asarray(seconds))
        os.replace(temporary, path)
        rows.append({"seq_ix": sid, "status": "computed", "seconds": seconds})
        dump_json(OUT / "onnx_progress.json", {"status": "running", "completed": len(rows), "total": total,
                  "last_seq_ix": sid, "elapsed_seconds": time.perf_counter() - started_all,
                  "rows": rows[-100:]})
        print(json.dumps({"stage": "onnx", "done": len(rows), "total": total, "seq_ix": sid, "seconds": seconds}), flush=True)
    dump_json(OUT / "onnx_progress.json", {"status": "completed", "completed": len(rows), "total": total,
              "elapsed_seconds": time.perf_counter() - started_all, "per_sequence": rows,
              "onnxruntime": ort.__version__, "threads": 1})


def delta(values: np.ndarray, lag: int) -> np.ndarray:
    out = np.zeros_like(values, np.float32)
    out[lag:] = values[lag:] - values[:-lag]
    return out


def ema_delta(values: np.ndarray, span: int) -> np.ndarray:
    d = delta(values, 1)
    out = np.empty_like(d, np.float32)
    state = np.zeros(values.shape[1], np.float32)
    alpha = np.float32(2 / (span + 1))
    for ix in range(len(values)):
        state = alpha * d[ix] + (1 - alpha) * state
        out[ix] = state
    return out


def f2_matrix(raw: np.ndarray, names: list[str]) -> np.ndarray:
    pos = {name: ix for ix, name in enumerate(RAW_COLUMNS)}
    result = np.empty((len(raw), len(names)), np.float32)
    parsed: list[tuple[int, str, int, str]] = []
    for column, name in enumerate(names):
        if name in pos:
            result[:, column] = raw[:, pos[name]]
            continue
        bits = name.split("_")
        kind, lag, raw_name = "_".join(bits[:2]), int(bits[2]), "_".join(bits[3:])
        parsed.append((column, kind, lag, raw_name))
    # Compute all requested EMA streams of one span in a single causal loop.
    # This is mathematically identical to one scalar loop per feature, but cuts
    # Python-loop count from O(features * rows) to O(spans * rows).
    for span in sorted({lag for _, kind, lag, _ in parsed if kind in {"p_ema", "vt_ema"}}):
        entries = [(column, raw_name) for column, kind, lag, raw_name in parsed
                   if lag == span and kind in {"p_ema", "vt_ema"}]
        raw_names = list(dict.fromkeys(name for _, name in entries))
        transformed = ema_delta(raw[:, [pos[name] for name in raw_names]], span)
        lookup = {name: ix for ix, name in enumerate(raw_names)}
        for column, raw_name in entries:
            result[:, column] = transformed[:, lookup[raw_name]]
    for lag in sorted({lag for _, kind, lag, _ in parsed if kind in {"p_delta", "vt_delta"}}):
        entries = [(column, raw_name) for column, kind, item_lag, raw_name in parsed
                   if item_lag == lag and kind in {"p_delta", "vt_delta"}]
        raw_names = list(dict.fromkeys(name for _, name in entries))
        transformed = delta(raw[:, [pos[name] for name in raw_names]], lag)
        lookup = {name: ix for ix, name in enumerate(raw_names)}
        for column, raw_name in entries:
            result[:, column] = transformed[:, lookup[raw_name]]
    return result


def groups() -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    pos = {name: ix for ix, name in enumerate(RAW_COLUMNS)}
    price = tuple(np.asarray([pos[f"i{instrument}_p{j}"] for j in js], np.int64)
                  for instrument, js in ((0, range(11)), (0, range(11, 22)), (1, range(11)), (1, range(11, 22))))
    volume = tuple(np.asarray([pos[f"i{instrument}_v{j}"] for j in js], np.int64)
                   for instrument, js in ((0, range(11)), (0, range(11, 22)), (1, range(11)), (1, range(11, 22))))
    return price, volume


def price_aggregates(raw: np.ndarray, price_groups: tuple[np.ndarray, ...]) -> np.ndarray:
    return np.column_stack([np.median(raw[:, group], axis=1) for group in price_groups]).astype(np.float64)


def ema_current(value: np.ndarray, span: int) -> np.ndarray:
    alpha = np.float32(2 / (span + 1))
    state = np.zeros(value.shape[1], np.float32)
    result = np.empty_like(value, np.float32)
    for ix, row in enumerate(value):
        state = (1 - alpha) * state + alpha * row
        result[ix] = state
    return result


def b_resid(raw: np.ndarray, price_groups: tuple[np.ndarray, ...]) -> np.ndarray:
    price = price_aggregates(raw, price_groups).astype(np.float32)
    values = []
    for span in (32, 256):
        residual = price - ema_current(price, span)
        energy = ema_current(residual * residual, span)
        values.append(residual / (np.sqrt(energy) + np.float32(1e-6)))
    return np.column_stack(values).reshape(len(raw), 2, 4).transpose(0, 2, 1).reshape(len(raw), 8).astype(np.float32)


def rolling_corr_lag(source: np.ndarray, target: np.ndarray, lag: int, window: int = 256) -> np.ndarray:
    result = np.zeros(len(source), np.float32)
    x, y = source[:-lag], target[lag:]
    sums = [np.concatenate(([0.0], np.cumsum(v, dtype=np.float64))) for v in (x, y, x*x, y*y, x*y)]
    index = np.arange(len(x)); left = np.maximum(0, index + 1 - window); count = index + 1 - left
    sx, sy, sxx, syy, sxy = (array[index + 1] - array[left] for array in sums)
    cov = sxy - sx * sy / count; vx = sxx - sx*sx/count; vy = syy - sy*sy/count
    corr = cov / np.sqrt(np.maximum(vx * vy, 1e-6)); corr[(count < window) | (vx <= 1e-6) | (vy <= 1e-6)] = 0
    result[lag:] = corr.astype(np.float32)
    return result


def b_lead(raw: np.ndarray, price_groups: tuple[np.ndarray, ...]) -> np.ndarray:
    price = price_aggregates(raw, price_groups); d = np.diff(price, axis=0, prepend=price[:1])
    n = len(raw); out = np.zeros((n, 2, 4), np.float32); lags = np.asarray((1, 2, 4, 8, 16), np.int32)
    for pair, (left, right) in enumerate(((0, 2), (1, 3))):
        forward = np.column_stack([rolling_corr_lag(d[:, right], d[:, left], int(lag)) for lag in lags])
        backward = np.column_stack([rolling_corr_lag(d[:, left], d[:, right], int(lag)) for lag in lags])
        fi = np.argmax(np.abs(forward), axis=1); bi = np.argmax(np.abs(backward), axis=1)
        fb = forward[np.arange(n), fi]; bb = backward[np.arange(n), bi]
        out[:, pair] = np.column_stack((fb, lags[fi], np.abs(fb)-np.abs(bb), (np.arange(n) >= 271).astype(np.float32)))
    return out.reshape(n, 8)


def b_detrend(raw: np.ndarray, price_groups: tuple[np.ndarray, ...]) -> np.ndarray:
    values = price_aggregates(raw, price_groups); n = len(values)
    def rms(window: int) -> np.ndarray:
        out = np.zeros((n, 4), np.float64); j = np.arange(window, dtype=np.float64)
        sj, sj2 = j.sum(), (j*j).sum(); den = window*sj2-sj*sj
        k = np.arange(n, dtype=np.float64)[:, None]
        sx = np.vstack((np.zeros((1,4)), np.cumsum(values, axis=0)))
        sx2 = np.vstack((np.zeros((1,4)), np.cumsum(values*values, axis=0)))
        skx = np.vstack((np.zeros((1,4)), np.cumsum(k*values, axis=0)))
        t=np.arange(window-1,n);lo=t-window+1
        a=sx[t+1]-sx[lo];b=sx2[t+1]-sx2[lo];c=skx[t+1]-skx[lo]-lo[:,None]*a
        slope=(window*c-sj*a)/den;intercept=(a-slope*sj)/window
        sse=b-2*intercept*a-2*slope*c+window*intercept*intercept+2*intercept*slope*sj+slope*slope*sj2
        out[t]=np.sqrt(np.maximum(sse/window,0))
        return out
    f64, f512 = rms(64), rms(512); out = np.zeros((n,4), np.float32); valid = np.arange(n) >= 511
    out[valid] = f64[valid] / (f512[valid] + 1e-6)
    return out


class BOCPDState:
    def __init__(self, streams: int = 4):
        from scipy.special import gammaln
        r = np.arange(129, dtype=np.float64); self.r = r; k = r + 2; a = 2 + .5*(r+1); df=2*a
        self.sf=(k+1)/(a*k); self.df=df
        self.norm=gammaln((df+1)/2)-gammaln(df/2)-.5*np.log(df*np.pi)-.5*np.log(self.sf)
        self.power=(df+1)/2; self.loghaz=np.r_[np.full(128,np.log(1/128)),0.0]
        self.lpg=np.log(127/128); self.fnorm=math.lgamma(2.5)-math.lgamma(2)-.5*math.log(4*np.pi); self.fpower=2.5
        self.streams=streams; self.lp=np.full((streams,129),-np.inf); self.mu=np.zeros((streams,129)); self.beta=np.ones((streams,129)); self.initial=False

    @staticmethod
    def lse(x: np.ndarray) -> np.ndarray:
        m=np.max(x,axis=1); return m+np.log(np.exp(x-m[:,None]).sum(axis=1))

    def step(self, z: np.ndarray) -> np.ndarray:
        z=np.asarray(z,np.float64).reshape(self.streams)
        if not self.initial:
            self.lp[:,0]=0; self.mu[:,0]=z/2; self.beta[:,0]=1+.25*z*z; self.initial=True
        else:
            d=z[:,None]-self.mu[:,:128]; beta=self.beta[:,:128]
            ell=self.norm[:128]-.5*np.log(beta)-self.power[:128]*np.log1p(d*d/(beta*self.sf[:128]*self.df[:128]))
            fresh=self.fnorm-self.fpower*np.log1p(z*z/4)
            lw=np.full_like(self.lp,-np.inf); lw[:,0]=fresh+self.lse(self.lp+self.loghaz); lw[:,1:]=self.lp[:,:128]+self.lpg+ell
            self.lp=lw-self.lse(lw)[:,None]
            oldk=np.arange(128,dtype=np.float64)+2; newk=oldk+1; nm=np.empty_like(self.mu); nb=np.empty_like(self.beta)
            nm[:,0]=z/2; nb[:,0]=1+.25*z*z; nm[:,1:]=(oldk*self.mu[:,:128]+z[:,None])/newk
            nb[:,1:]=beta+.5*(oldk/newk)*d*d; self.mu,self.beta=nm,nb
        p=np.exp(self.lp); terms=np.zeros_like(p); np.multiply(p,self.lp,out=terms,where=p>0)
        return np.column_stack((p[:,:5].sum(1),p@self.r,-terms.sum(1)))


def b_bocpd(raw: np.ndarray, price_groups: tuple[np.ndarray, ...], value: dict) -> np.ndarray:
    levels=price_aggregates(raw, price_groups); median=np.asarray(value["median"]); scale=np.asarray(value["scale"])
    state=BOCPDState(); out=np.empty((len(raw),12),np.float32); previous=levels[0]
    for ix,row in enumerate(levels):
        difference=np.zeros(4) if ix==0 else row-previous; previous=row
        z=np.clip((difference-median)/scale,-20,20); out[ix]=state.step(z).reshape(-1)
    return out


def b_bocpd_many(raws: list[np.ndarray], price_groups: tuple[np.ndarray, ...], value: dict) -> list[np.ndarray]:
    levels=np.stack([price_aggregates(raw,price_groups) for raw in raws]); batch=len(raws)
    median=np.asarray(value["median"]);scale=np.asarray(value["scale"]);state=BOCPDState(batch*4)
    out=np.empty((batch,levels.shape[1],4,3),np.float32);previous=levels[:,0]
    for ix in range(levels.shape[1]):
        current=levels[:,ix];difference=np.zeros_like(current) if ix==0 else current-previous;previous=current
        z=np.clip((difference-median[None,:])/scale[None,:],-20,20)
        out[:,ix]=state.step(z.reshape(-1)).reshape(batch,4,3)
    return [out[ix].reshape(len(raws[ix]),12) for ix in range(batch)]


def group_pca(raw: np.ndarray, feature_groups: tuple[np.ndarray, ...], value: dict) -> np.ndarray:
    means=[np.asarray(x,np.float32) for x in value["mean"]]; scales=[np.asarray(x,np.float32) for x in value["scale"]]
    components=[np.asarray(x,np.float32) for x in value["components"]]
    return np.column_stack([((raw[:,g]-m)/s)@c.T for g,m,s,c in zip(feature_groups,means,scales,components)]).astype(np.float32)


def b_matrix(raw: np.ndarray, base: np.ndarray, parameters: dict) -> np.ndarray:
    price_groups, volume_groups = groups()
    parts=[base, b_resid(raw,price_groups), b_lead(raw,price_groups), b_detrend(raw,price_groups),
           b_bocpd(raw,price_groups,parameters["BOCPD"]), group_pca(raw,volume_groups,parameters["R12"]),
           group_pca(raw,price_groups,parameters["R06"])]
    result=np.column_stack(parts).astype(np.float32)
    if result.shape != (len(raw),252) or not np.isfinite(result).all():
        raise RuntimeError(f"invalid B-252 matrix {result.shape}")
    return result


def boost_stage(valid: Path, mask: Path, limit: int | None = None) -> None:
    import xgboost as xgb
    vf,mf=validate_sources(valid,mask); target=CACHE/"boost"; target.mkdir(parents=True,exist_ok=True)
    with np.load(A_PRED,allow_pickle=False) as saved: names=saved["feature_names"].astype(str).tolist()
    bmeta=json.loads(B_METRICS.read_text(encoding="utf-8")); bnames=bmeta["feature_names"]
    if names != bnames[:192]: raise RuntimeError("A/B base schemas differ")
    parameters=json.loads(B_PARAMS.read_text(encoding="utf-8"))["parameters"]
    a=xgb.Booster(); a.load_model(A_MODEL); a.set_param({"nthread":1})
    b=xgb.Booster(); b.load_model(B_MODEL); b.set_param({"nthread":1})
    total=min(vf.metadata.num_row_groups,limit or vf.metadata.num_row_groups); rows=[]; started_all=time.perf_counter()
    price_groups,volume_groups=groups();cache_version="joint-boost-v2-batched-bocpd"
    for chunk_start in range(0,total,8):
        work=[]
        for rg in range(chunk_start,min(total,chunk_start+8)):
            batch=read_batch(vf,mf,rg);sid=int(batch["seq"][0]);path=target/f"seq_{sid}.npz"
            valid_cache=False
            if path.exists():
                with np.load(path,allow_pickle=False) as z:
                    valid_cache=("cache_version" in z and str(z["cache_version"])==cache_version and
                                 int(z["seq_ix"][0])==sid and z["a_prediction"].shape==(19901,2))
                    if valid_cache:rows.append({"seq_ix":sid,"status":"reused","seconds":float(z["seconds"])})
            if not valid_cache:work.append((batch,sid,path))
        if not work:continue
        prepared=[]
        for batch,sid,path in work:
            t=time.perf_counter();f2=f2_matrix(batch["raw"],names);f2_seconds=time.perf_counter()-t
            need=batch["need"];t=time.perf_counter();ap=a.inplace_predict(f2[need],iteration_range=(0,600));a_seconds=time.perf_counter()-t
            t=time.perf_counter();other=[b_resid(batch["raw"],price_groups),b_lead(batch["raw"],price_groups),b_detrend(batch["raw"],price_groups),
                group_pca(batch["raw"],volume_groups,parameters["R12"]),group_pca(batch["raw"],price_groups,parameters["R06"])];other_seconds=time.perf_counter()-t
            prepared.append((batch,sid,path,f2,ap,f2_seconds,a_seconds,other,other_seconds))
        t=time.perf_counter();bocpd=b_bocpd_many([item[0]["raw"] for item in prepared],price_groups,parameters["BOCPD"]);bocpd_total=time.perf_counter()-t
        for item,boc in zip(prepared,bocpd,strict=True):
            batch,sid,path,f2,ap,f2_seconds,a_seconds,other,other_seconds=item;need=batch["need"]
            # Historical order: RESID, LEAD, DETREND, BOCPD, R12, R06.
            bm=np.column_stack([f2,other[0],other[1],other[2],boc,other[3],other[4]]).astype(np.float32)
            t=time.perf_counter();bp=b.inplace_predict(bm[need]);b_seconds=time.perf_counter()-t
            b_feature_seconds=other_seconds+bocpd_total/len(prepared);seconds=f2_seconds+a_seconds+b_feature_seconds+b_seconds
            temporary=path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary,cache_version=np.asarray(cache_version),seq_ix=batch["seq"][need],step_in_seq=batch["step"][need],
                                a_prediction=np.asarray(ap,np.float32),b_prediction=np.asarray(bp,np.float32),seconds=np.asarray(seconds),
                                f2_seconds=np.asarray(f2_seconds),a_tree_seconds=np.asarray(a_seconds),b_extra_seconds=np.asarray(b_feature_seconds),
                                b_tree_seconds=np.asarray(b_seconds))
            os.replace(temporary,path);rows.append({"seq_ix":sid,"status":"computed","seconds":seconds,"f2_seconds":f2_seconds,
                "a_tree_seconds":a_seconds,"b_extra_seconds":b_feature_seconds,"b_tree_seconds":b_seconds})
            print(json.dumps({"stage":"boost","done":len(rows),"total":total,"seq_ix":sid,"seconds":seconds}),flush=True)
        dump_json(OUT/"boost_progress.json",{"status":"running","completed":len(rows),"total":total,"last_seq_ix":prepared[-1][1],
                  "elapsed_seconds":time.perf_counter()-started_all,"rows":rows[-100:]})
    dump_json(OUT/"boost_progress.json",{"status":"completed","completed":len(rows),"total":total,
              "elapsed_seconds":time.perf_counter()-started_all,"per_sequence":rows,"xgboost":xgb.__version__,"threads":1})


def target_wp(y: np.ndarray, p: np.ndarray) -> float:
    yy=np.clip(np.asarray(y,np.float32),-2,2).astype(np.float64); pp=np.clip(np.asarray(p,np.float32),-2,2).astype(np.float64)
    w=np.abs(yy); sw=w.sum()
    if sw < 1e-8: return 0.0
    ym=np.dot(w,yy)/sw; pm=np.dot(w,pp)/sw; yc=yy-ym; pc=pp-pm
    den=math.sqrt(np.dot(w,yc*yc)*np.dot(w,pc*pc))
    return float(np.clip(np.dot(w,yc*pc)/den,-1,1)) if den>1e-8 else 0.0


def score(y: np.ndarray,p: np.ndarray) -> dict:
    t0=target_wp(y[:,0],p[:,0]);t1=target_wp(y[:,1],p[:,1]);return {"t0":t0,"t1":t1,"global_wp":(t0+t1)/2,"rows":len(y)}


def calibrate(y: np.ndarray,p: np.ndarray) -> tuple[np.ndarray,list[dict]]:
    out=np.empty_like(p,np.float64); params=[]
    for k in range(2):
        yy=np.clip(y[:,k],-2,2).astype(np.float64);xx=p[:,k].astype(np.float64);w=np.abs(yy);sw=w.sum()
        ym=np.dot(w,yy)/sw;xm=np.dot(w,xx)/sw;cov=np.dot(w,(xx-xm)*(yy-ym));var=np.dot(w,(xx-xm)**2)
        slope=cov/max(var,1e-30);intercept=ym-slope*xm;out[:,k]=slope*p[:,k]+intercept
        params.append({"target":f"t{k}","slope":float(slope),"intercept":float(intercept)})
    return out,params


def apply_calibration(p: np.ndarray,params:list[dict]) -> np.ndarray:
    out=np.empty_like(p,np.float64)
    for k,item in enumerate(params): out[:,k]=item["slope"]*p[:,k]+item["intercept"]
    return out


def optimize_alpha(y:np.ndarray,x:np.ndarray,g:np.ndarray) -> tuple[float,float]:
    grid=np.linspace(0,1,101); values=[score(y,a*x+(1-a)*g)["global_wp"] for a in grid]; center=grid[int(np.argmax(values))]
    fine=np.unique(np.clip(np.arange(center-.02,center+.0201,.001),0,1)); fv=[score(y,a*x+(1-a)*g)["global_wp"] for a in fine]
    ix=int(np.argmax(fv));return float(fine[ix]),float(fv[ix])


def load_cache(ids:list[int]) -> dict[str,np.ndarray]:
    result={key:[] for key in ("seq","step","scored","target","onnx","router","a","b")}; route_names=None
    for sid in ids:
        with np.load(CACHE/"onnx"/f"seq_{sid}.npz",allow_pickle=False) as o, np.load(CACHE/"boost"/f"seq_{sid}.npz",allow_pickle=False) as x:
            if not np.array_equal(o["seq_ix"],x["seq_ix"]) or not np.array_equal(o["step_in_seq"],x["step_in_seq"]):
                raise RuntimeError(f"cache key mismatch for {sid}")
            result["seq"].append(o["seq_ix"].copy());result["step"].append(o["step_in_seq"].copy());result["scored"].append(o["is_scored"].copy())
            result["target"].append(o["targets"].copy());result["onnx"].append(o["prediction"].copy());result["router"].append(o["router"].copy())
            result["a"].append(x["a_prediction"].copy());result["b"].append(x["b_prediction"].copy());route_names=o["router_names"].astype(str).tolist()
    return {**{key:np.concatenate(value) for key,value in result.items()},"router_names":route_names}


def finalize_stage(valid:Path,mask:Path) -> None:
    ids=json.loads((OUT/"sequence_ids.json").read_text(encoding="utf-8")); ordered=sorted(ids,key=lambda x:stable_hash(int(x)))
    discovery_ids=ordered[:len(ordered)//2]; verification_ids=ordered[len(ordered)//2:]
    discovery=load_cache(discovery_ids); verification=load_cache(verification_ids)
    ds=discovery["scored"];vs=verification["scored"]
    y_d=discovery["target"][ds];y_v=verification["target"][vs]
    params={}; calibrated={}
    for model in ("onnx","a","b"):
        calibrated[model],params[model]=calibrate(y_d,discovery[model][ds])
    vcal={model:apply_calibration(verification[model][vs],params[model]) for model in params}
    scores=[]
    for model,label in (("onnx","onnx_raw"),("a","weighted_f2_192_raw"),("b","b_252_raw")):
        scores.append({"scope":"verification","model":label,**score(y_v,verification[model][vs])})
        scores.append({"scope":"verification","model":label.replace("raw","calibrated"),**score(y_v,vcal[model])})
    blends={}
    for model in ("a","b"):
        alpha,_=optimize_alpha(y_d,calibrated[model],calibrated["onnx"]); blends[model]={"alpha_boost":alpha}
        pred=alpha*vcal[model]+(1-alpha)*vcal["onnx"]
        scores.append({"scope":"verification","model":f"constant_blend_{model}","alpha_boost":alpha,**score(y_v,pred)})

    router_rows=[]; selected_configs={}; names=discovery["router_names"]
    for budget in (.10,.25,.50,1.0):
        alpha=blends["a"]["alpha_boost"]
        correction_d=alpha*(calibrated["a"]-calibrated["onnx"])
        correction_v=alpha*(vcal["a"]-vcal["onnx"])
        candidates=[]
        if budget == 1.0:
            candidates=[("all","all",0.0,np.ones(len(discovery["router"]),bool),np.ones(len(verification["router"]),bool))]
        else:
            for j,name in enumerate(names):
                for direction in ("high","low"):
                    q=1-budget if direction=="high" else budget; threshold=float(np.quantile(discovery["router"][:,j],q))
                    md=discovery["router"][:,j]>=threshold if direction=="high" else discovery["router"][:,j]<=threshold
                    mv=verification["router"][:,j]>=threshold if direction=="high" else verification["router"][:,j]<=threshold
                    # Discrete fields can have a large mass at the threshold
                    # (for example, activity == 0).  Such a rule does not meet
                    # the advertised compute budget and is not a valid candidate.
                    if abs(float(md.mean())-budget) <= max(.01,.10*budget):
                        candidates.append((name,direction,threshold,md,mv))
            # Causal deterministic hash is an uninformative, budget-faithful
            # control and guarantees that every requested budget is feasible.
            def hash_uniform(seq:np.ndarray,step:np.ndarray) -> np.ndarray:
                x=(seq.astype(np.uint64)*np.uint64(0x9E3779B185EBCA87)+step.astype(np.uint64)*np.uint64(0xC2B2AE3D27D4EB4F)+np.uint64(SEED))
                x^=x>>np.uint64(30);x*=np.uint64(0xBF58476D1CE4E5B9);x^=x>>np.uint64(27);x*=np.uint64(0x94D049BB133111EB);x^=x>>np.uint64(31)
                return x.astype(np.float64)/float(2**64-1)
            hd=hash_uniform(discovery["seq"],discovery["step"]);hv=hash_uniform(verification["seq"],verification["step"])
            candidates.append(("deterministic_hash","low",budget,hd<budget,hv<budget))
        best=(-np.inf,None)
        for name,direction,threshold,md,mv in candidates:
            mds=md[ds]; base=calibrated["onnx"].copy()
            for gamma in np.linspace(0,1.5,31):
                pred=base+float(gamma)*mds[:,None]*correction_d
                value=score(y_d,pred)["global_wp"]
                if value>best[0]:best=(value,(name,direction,threshold,float(gamma),md,mv))
        _,(name,direction,threshold,gamma,md,mv)=best; pred=vcal["onnx"]+gamma*mv[vs,None]*correction_v
        row={"budget":budget,"feature":name,"direction":direction,"threshold":threshold,"gamma":gamma,
             "discovery_global_wp":best[0],"verification_call_share_all_required":float(mv.mean()),
             "verification_call_share_scored":float(mv[vs].mean()),**score(y_v,pred)}
        router_rows.append(row);selected_configs[str(budget)]=row
        scores.append({"scope":"verification","model":f"routed_a_{budget:.2f}",**score(y_v,pred)})

    characteristic=[]
    for j,name in enumerate(names):
        s=verification["router"][vs,j];u=verification["router"][~vs,j];den=math.sqrt((s.var()+u.var())/2)
        characteristic.append({"feature":name,"scored_mean":float(s.mean()),"unscored_mean":float(u.mean()),
          "standardized_mean_difference":float((s.mean()-u.mean())/den) if den>0 else 0.0,
          "scored_q10":float(np.quantile(s,.1)),"scored_q50":float(np.median(s)),"scored_q90":float(np.quantile(s,.9)),
          "unscored_q10":float(np.quantile(u,.1)),"unscored_q50":float(np.median(u)),"unscored_q90":float(np.quantile(u,.9))})
    write_csv(OUT/"tables/verification_scores.csv",scores);write_csv(OUT/"tables/router_budgets.csv",router_rows);write_csv(OUT/"tables/mask_characteristics.csv",characteristic)
    config={"status":"selected_on_discovery","split":{"seed":SEED,"method":"blake2b stable order half split",
            "discovery_sequences":discovery_ids,"verification_sequences":verification_ids},"calibration":params,"blends":blends,
            "routers":selected_configs,"models":{"onnx":str(ONNX_MODEL),"a":str(A_MODEL),"b":str(B_MODEL)},
            "schemas":{"raw":RAW_COLUMNS,"f2":json.loads(B_METRICS.read_text(encoding="utf-8"))["feature_names"][:192]},
            "router_features":names}
    dump_json(OUT/"solution_config.json",config)
    summary={"status":"quality_completed","scores":scores,"router_budgets":router_rows,"calibration":params,
             "split":{"discovery_sequences":len(discovery_ids),"verification_sequences":len(verification_ids),
                      "discovery_scored_rows":int(ds.sum()),"verification_scored_rows":int(vs.sum())},
             "mask_audit":json.loads((OUT/"mask_audit.json").read_text(encoding="utf-8")),
             "versions":{"python":sys.version,"numpy":np.__version__,"pyarrow":pq.__version__ if hasattr(pq,"__version__") else "via pyarrow",
                         "platform":platform.platform(),"host":socket.gethostname()},
             "protected_validation_read":True,"new_main_models_trained":False}
    dump_json(OUT/"quality_summary.json",summary)
    print(json.dumps({"stage":"finalize","verification_scores":scores,"routers":router_rows}))


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("mask","onnx","boost","finalize"));parser.add_argument("--valid",type=Path,required=True);parser.add_argument("--mask",type=Path,required=True);parser.add_argument("--limit",type=int)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.stage=="mask":mask_stage(args.valid,args.mask)
    elif args.stage=="onnx":onnx_stage(args.valid,args.mask,args.limit)
    elif args.stage=="boost":boost_stage(args.valid,args.mask,args.limit)
    else:finalize_stage(args.valid,args.mask)


if __name__=="__main__":main()
