"""Deterministic row-group selection and bounded-memory TRAIN profiles."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def family_of(name: str) -> str:
    if name.startswith("a"):
        return "a"
    token = name.split("_")[-1]
    return token[:2] if token.startswith(("dp", "dv")) else token[0]


def choose_row_groups(n_groups: int = 10_607) -> dict:
    rng = np.random.default_rng(1729)
    segments = [(j * n_groups // 8, (j + 1) * n_groups // 8) for j in range(8)]
    pilot: set[int] = set()
    for lo, hi in segments:
        pilot.update(map(int, rng.choice(np.arange(lo, hi), 2, replace=False)))
    used = set(pilot)
    neighbors, controls = [], []
    for segment, (lo, hi) in enumerate(segments):
        starts = np.array([g for g in range(lo, hi - 1) if g not in used and g + 1 not in used])
        rng.shuffle(starts)
        selected = []
        for group in starts:
            group = int(group)
            if group not in used and group + 1 not in used:
                selected.append((group, group + 1))
                used.update((group, group + 1))
                if len(selected) == 4:
                    break
        if len(selected) != 4:
            raise ValueError(f"could not select four adjacent pairs in segment {segment}")
        for pair_ix, pair in enumerate(selected):
            candidates = np.array(sorted(set(range(lo, hi)) - used))
            rng.shuffle(candidates)
            control = None
            for i, a in enumerate(candidates):
                for b in candidates[i + 1 :]:
                    if abs(int(a) - int(b)) > 1:
                        control = (int(a), int(b))
                        break
                if control is not None:
                    break
            if control is None:
                raise ValueError(f"could not select a control pair in segment {segment}")
            used.update(control)
            neighbors.append({"segment": segment, "pair": pair_ix, "groups": pair})
            controls.append({"segment": segment, "pair": pair_ix, "groups": control})
    assert len(pilot) == 16 and len(used) == 144
    assert len({g for p in neighbors for g in p["groups"]}) == 64
    assert all(abs(a - b) > 1 for p in controls for a, b in [p["groups"]])
    return {"segments": segments, "pilot": sorted(pilot), "neighbor_pairs": neighbors,
            "control_pairs": controls, "main_groups": sorted(used - pilot),
            "all_groups": sorted(used), "seed": 1729}


def read_batch(parquet, group: int, features: list[str], targets: list[str]):
    table = parquet.read_row_group(group, columns=["seq_ix", "step_in_seq", *features, *targets])
    if table.num_rows != 20_000:
        raise ValueError(f"row group {group}: expected 20,000 rows, got {table.num_rows}")
    seq, steps = table["seq_ix"].to_numpy(), table["step_in_seq"].to_numpy()
    if not np.all(seq == seq[0]) or not np.array_equal(steps, np.arange(20_000)):
        raise ValueError(f"row group {group}: sequence contract failed")
    x = np.column_stack([table[n].to_numpy() for n in features]).astype(np.float64)
    y = np.column_stack([table[n].to_numpy() for n in targets]).astype(np.float64)
    return int(seq[0]), x, y


def make_profiles(batch_id: int, group: int, side: str, values: np.ndarray,
                  names: list[str], spans: dict) -> list[dict]:
    records = []
    for span, (start, stop) in spans.items():
        block = values[start:stop]
        for column, name in enumerate(names):
            raw = block[:, column]
            valid = raw[np.isfinite(raw)]
            n_nan, n_pos, n_neg = int(np.isnan(raw).sum()), int(np.isposinf(raw).sum()), int(np.isneginf(raw).sum())
            records.append({
                "batch_id": batch_id, "row_group": group, "side": side, "span": span,
                "feature": name, "family": family_of(name), "n": len(raw),
                "finite_n": len(valid), "nan_n": n_nan, "posinf_n": n_pos, "neginf_n": n_neg,
                "finite_frac": len(valid) / len(raw), "nan_frac": n_nan / len(raw),
                "posinf_frac": n_pos / len(raw), "neginf_frac": n_neg / len(raw),
                "mean": float(np.mean(valid)) if len(valid) else np.nan,
                "std": float(np.std(valid, ddof=0)) if len(valid) else np.nan,
                "q10": float(np.quantile(valid, .1, method="linear")) if len(valid) else np.nan,
                "q50": float(np.quantile(valid, .5, method="linear")) if len(valid) else np.nan,
                "q90": float(np.quantile(valid, .9, method="linear")) if len(valid) else np.nan,
                "constant": bool(np.min(valid) == np.max(valid)) if len(valid) else None,
            })
    return records


def feature_families(names: list[str]) -> dict[str, list[str]]:
    families = {family: [name for name in names if family_of(name) == family]
                for family in ("p", "v", "dp", "dv", "a")}
    if any(not values for values in families.values()):
        raise ValueError("TRAIN schema is missing a feature family")
    return families
