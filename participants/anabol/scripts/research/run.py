"""Run the approved, descriptive H0 batch-profile analysis."""
from __future__ import annotations

import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq
import scipy
import sklearn

from .dataset import choose_row_groups, feature_families, make_profiles, read_batch
from .statistics import (cluster, distances, profile_matrix, scale_profiles, silhouette_samples,
                         stability)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def run(config: dict, train_path: str | Path, output_dir: str | Path) -> dict:
    train_path, output_dir = Path(train_path).expanduser().resolve(), Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty run directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet = pq.ParquetFile(train_path)
    meta = parquet.metadata
    if meta.num_rows != 212_140_000 or meta.num_row_groups != 10_607:
        raise ValueError("TRAIN metadata differs from the approved H0 protocol")
    names = parquet.schema_arrow.names
    features, targets = names[3:-2], names[-2:]
    if len(features) != 112 or targets != ["t0", "t1"]:
        raise ValueError("unexpected TRAIN schema")
    family_columns = feature_families(features)
    selection = choose_row_groups(meta.num_row_groups)
    seq_by_group = {}
    for group in selection["all_groups"]:
        table = parquet.read_row_group(group, columns=["seq_ix", "step_in_seq"])
        if table.num_rows != 20_000 or len(np.unique(table["seq_ix"].to_numpy())) != 1:
            raise ValueError(f"selected row group {group} violates the one-sequence contract")
        if not np.array_equal(table["step_in_seq"].to_numpy(), np.arange(20_000)):
            raise ValueError(f"selected row group {group} has invalid step order")
        seq_by_group[group] = int(table["seq_ix"][0].as_py())
    if len(set(seq_by_group.values())) != len(seq_by_group):
        raise ValueError("selected row groups contain duplicate seq_ix; protocol requires stop")
    selection["seq_by_group"] = {str(k): v for k, v in seq_by_group.items()}
    selection["main_ids"] = {str(g): seq_by_group[g] for g in selection["main_groups"]}

    spans = {"full": (0, 20_000), "first_half": (0, 10_000), "second_half": (10_000, 20_000)}
    profiles = []
    # Pilot is only an I/O and contract check; its profiles are not in the analysis.
    for group in selection["pilot"]:
        seq, x, y = read_batch(parquet, group, features, targets)
        assert seq == seq_by_group[group] and x.shape == (20_000, 112) and y.shape == (20_000, 2)
    for group in selection["main_groups"]:
        seq, x, y = read_batch(parquet, group, features, targets)
        assert seq == seq_by_group[group]
        profiles += make_profiles(seq, group, "X", x, features, spans)
        profiles += make_profiles(seq, group, "Y", y, targets, spans)
    profile_frame = pd.DataFrame(profiles)
    ids = [seq_by_group[g] for g in selection["main_groups"]]
    matrix, columns, families = profile_matrix(profile_frame, ids, features)
    z, active_columns, scale_rows, family_masks = scale_profiles(matrix, columns, families)
    d = distances(z, family_masks)
    curve, best_k, labels, _ = cluster(d, ids)

    selected_label = {seq: int(label) for seq, label in zip(ids, labels)} if labels is not None else {}
    cluster_rows = []
    silhouette_values = silhouette_samples(d, labels, metric="precomputed") if labels is not None else None
    for i, seq in enumerate(ids):
        group = selection["main_groups"][i]
        cluster_rows.append({"seq_ix": seq, "row_group": group,
                             "segment": next(j for j, (lo, hi) in enumerate(selection["segments"])
                                             if lo <= group < hi),
                             "cluster": selected_label.get(seq),
                             "silhouette": float(silhouette_values[i]) if silhouette_values is not None else np.nan})

    pair_rows = []
    group_pos = {seq_by_group[g]: i for i, g in enumerate(selection["main_groups"])}
    for neighbor, control in zip(selection["neighbor_pairs"], selection["control_pairs"]):
        ng = neighbor["groups"]
        cg = control["groups"]
        dn = d[group_pos[seq_by_group[ng[0]]], group_pos[seq_by_group[ng[1]]]]
        dc = d[group_pos[seq_by_group[cg[0]]], group_pos[seq_by_group[cg[1]]]]
        pair_rows.append({"segment": neighbor["segment"], "pair": neighbor["pair"],
                          "neighbor_groups": f"{ng[0]}-{ng[1]}",
                          "control_groups": f"{cg[0]}-{cg[1]}",
                          "control_gap": abs(cg[0] - cg[1]), "neighbor_distance": dn,
                          "control_distance": dc, "control_minus_neighbor": dc - dn})
    pairs = pd.DataFrame(pair_rows)
    delta = pairs["control_minus_neighbor"].to_numpy()
    pair_summary = {"n_pairs": len(delta), "median_control_minus_neighbor": float(np.median(delta)),
                    "iqr_control_minus_neighbor": float(np.quantile(delta, .75) - np.quantile(delta, .25)),
                    "positive": int(np.sum(delta > 0)), "zero": int(np.sum(delta == 0)),
                    "negative": int(np.sum(delta < 0)),
                    "by_segment": pairs.groupby("segment")["control_minus_neighbor"].agg(
                        ["count", "median", "min", "max"]).reset_index().to_dict("records")}
    stability_rows, jaccard_rows = stability(z, family_masks, ids, labels,
                                              n=int(config["stability_replicates"]),
                                              seed=int(config["stability_seed"]))
    leave_out = []
    for family in family_masks:
        d_lofo = distances(z, family_masks, omit=family)
        lo_curve, lo_k, lo_labels, _ = cluster(d_lofo, ids)
        ari = float(sklearn.metrics.adjusted_rand_score(labels, lo_labels)) if labels is not None and lo_labels is not None else np.nan
        leave_out.append({"omitted_family": family, "selected_k": lo_k, "ari_vs_full": ari})

    profile_frame.to_csv(output_dir / "batch_profiles.csv", index=False)
    pairs.to_csv(output_dir / "neighbor_control_pairs.csv", index=False)
    pd.DataFrame(cluster_rows).to_csv(output_dir / "cluster_assignments.csv", index=False)
    pd.DataFrame(curve).to_csv(output_dir / "silhouette_curve.csv", index=False)
    pd.DataFrame(scale_rows).to_csv(output_dir / "distance_coordinates.csv", index=False)
    pd.DataFrame(stability_rows).to_csv(output_dir / "resample_stability.csv", index=False)
    pd.DataFrame(jaccard_rows).to_csv(output_dir / "cluster_jaccard.csv", index=False)
    pd.DataFrame(leave_out).to_csv(output_dir / "leave_one_family_out.csv", index=False)
    np.savez_compressed(output_dir / "distance_matrix.npz", ids=np.asarray(ids), distance=d)

    finite_profiles = profile_frame.query("side == 'X' and span == 'full'")
    constants = finite_profiles.groupby("family")["constant"].agg(
        constant_count=lambda s: int((s == True).sum()), evaluable=lambda s: int(s.notna().sum()))
    constants["constant_share"] = constants["constant_count"] / constants["evaluable"]
    run_info = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": {"path": str(train_path), "size_bytes": train_path.stat().st_size,
                   "mtime_ns": train_path.stat().st_mtime_ns, "rows": meta.num_rows,
                   "row_groups": meta.num_row_groups, "rows_per_group": meta.row_group(0).num_rows,
                   "schema": names},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "pyarrow": pyarrow.__version__,
                     "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "config": config, "selection": selection,
        "counts": {"main_batches": len(ids), "pilot_batches": len(selection["pilot"]),
                   "profile_rows": len(profile_frame)},
        "distance": {"active_coordinates": len(active_columns),
                     "scale_counts": pd.Series([r["scale"] for r in scale_rows]).value_counts().to_dict(),
                     "excluded_undefined": sum(r["excluded_undefined"] for r in scale_rows),
                     "excluded_no_variation": sum(r["scale"] == "no_variation" for r in scale_rows)},
        "constant_share_by_family": constants.reset_index().to_dict("records"),
        "neighbor_control": pair_summary,
        "clustering": {"silhouette_curve": curve, "selected_k": best_k,
                       "mean_silhouette": next((r["mean_silhouette"] for r in curve if r["k"] == best_k), None),
                       "cluster_sizes": pd.Series(labels).value_counts().sort_index().to_dict()
                       if labels is not None else None},
        "stability": {"partition_found": labels is not None,
                      "replicates_with_partition": sum(r["partition_found"] for r in stability_rows),
                      "median_ari": float(np.nanmedian([r["ari"] for r in stability_rows]))
                      if stability_rows and np.isfinite([r["ari"] for r in stability_rows]).any() else None,
                      "leave_one_family_out": leave_out},
    }
    (output_dir / "manifest.json").write_text(json.dumps(run_info, indent=2, default=_json_default))
    return run_info


def run_from_environment(config_path: str | Path, output_dir: str | Path) -> dict:
    import yaml
    config = yaml.safe_load(Path(config_path).read_text())
    train_path = os.environ.get("ANABOL_TRAIN_PATH", config["data"]["train_path"])
    return run(config["experiment"], train_path, output_dir)
