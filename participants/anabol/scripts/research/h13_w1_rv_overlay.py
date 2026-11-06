"""Overlay exact-W1 classes on H13 rolling R/V cluster plots."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "data/outputs/H13_overlap_rv_sensitivity"
W1 = P / "w1_exact"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    rv = load_module("h13_rv_overlay_base", ROOT / "scripts/research/h13_overlap_rv_sensitivity.py")
    w1 = load_module("h13_w1_overlay_base", ROOT / "scripts/research/h13_overlap_w1_exact.py")
    manifest = pd.read_csv(W1 / "sample_manifest.csv")
    pick = manifest[(manifest.scope == "cv") & (manifest.fold == 0) &
                    (manifest.arm == "shared") &
                    (manifest.object_type == "rolling_silhouette_sample")]
    keys = list(zip(pick.row_group_index.astype(int), pick.window_index_or_endpoint.astype(int)))
    assert len(keys) == 1000

    by_group = {}
    for group, endpoint in keys:
        by_group.setdefault(group, []).append(endpoint)
    pf = pq.ParquetFile(rv.DATA)
    rv_parts = []
    w1_parts = {0: [], 1: []}
    h8_scales = np.load(ROOT / rv.CFG["cache"]["h8_scales"])
    for group, endpoints in by_group.items():
        x = rv.read_group(pf, group)
        view = np.lib.stride_tricks.sliding_window_view(x, rv.W, axis=0)[np.asarray(endpoints) - (rv.W - 1)]
        rv_parts.append(rv.rv_from_windows(view, h8_scales[0]))
        row_major = view.transpose(0, 2, 1)
        for unit in (0, 1):
            w1_parts[unit].append(w1.profile_windows(row_major, unit))
    rv_points_all = np.concatenate(rv_parts)
    profiles = {unit: np.concatenate(w1_parts[unit]) for unit in (0, 1)}
    assert len(rv_points_all) == 1000 and all(len(profiles[u]) == 1000 for u in (0, 1))

    rv_params = json.loads((P / "model_parameters.json").read_text())["models"]
    rv_agreement = pd.read_csv(P / "cv_arm_agreement.csv")
    w1_agreement = pd.read_csv(W1 / "cv_arm_agreement.csv")
    rv_map_rows = rv_agreement[(rv_agreement.fold == 0) & (rv_agreement.eval_scope == "nonoverlap")]
    w1_map_rows = w1_agreement[(w1_agreement.fold == 0) & (w1_agreement.eval_scope == "nonoverlap_test")]
    w1_scales = np.load(W1 / "scales_cv.npy")
    medoids_w1 = np.load(W1 / "sorted_medoid_profiles.npz")
    colors = {0: "#315f9b", 1: "#b74438"}
    markers = {0: "o", 1: "^"}
    output_dir = W1 / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    for unit_ix in (0, 1):
        unit = f"i{unit_ix}"
        point = rv_points_all[:, 2 * unit_ix:2 * unit_ix + 2]
        rv_map_row = rv_map_rows[rv_map_rows.unit == unit].iloc[0]
        w1_map_row = w1_map_rows[w1_map_rows.unit == unit].iloc[0]
        rv_overlap_map = {0: int(rv_map_row.overlap_label0_to_nonoverlap),
                          1: int(rv_map_row.overlap_label1_to_nonoverlap)}
        w1_overlap_map = {0: int(w1_map_row.overlap_label0_to_nonoverlap),
                          1: int(w1_map_row.overlap_label1_to_nonoverlap)}
        w1_labels_by_arm = {}
        for arm in ("nonoverlap", "overlap"):
            medoid_key = f"cv_f0_{unit}_{arm}"
            med = medoids_w1[medoid_key]
            scale = w1_scales[0, unit_ix]
            z = (profiles[unit_ix] / scale[None, :, None]).reshape(len(keys), -1)
            zm = (med / scale[None, :, None]).reshape(2, -1)
            labels = cdist(z, zm, metric="cityblock").argmin(axis=1)
            if arm == "overlap":
                labels = np.asarray([w1_overlap_map[int(v)] for v in labels], dtype=np.int8)
            w1_labels_by_arm[arm] = labels

        models = {}
        rv_labels_by_arm = {}
        for model in rv_params:
            if model["split"] == "f0" and model["unit"] == unit:
                models[model["arm"]] = model
        assert set(models) == {"nonoverlap", "overlap"}
        for arm, model in models.items():
            z = (point - np.asarray(model["train_mean"])) / np.asarray(model["train_std"])
            labels = cdist(z, np.asarray(model["medoids_standardized"])).argmin(axis=1)
            if arm == "overlap":
                labels = np.asarray([rv_overlap_map[int(v)] for v in labels], dtype=np.int8)
            rv_labels_by_arm[arm] = labels

        qlo = np.quantile(point, 0.01, axis=0)
        qhi = np.quantile(point, 0.99, axis=0)
        pad = 0.08 * (qhi - qlo + 1e-12)
        gx = np.linspace(qlo[0] - pad[0], qhi[0] + pad[0], 120)
        gy = np.linspace(qlo[1] - pad[1], qhi[1] + pad[1], 120)
        xx, yy = np.meshgrid(gx, gy)
        grid = np.column_stack([xx.ravel(), yy.ravel()])
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
        for ax, arm in zip(axes, ("nonoverlap", "overlap")):
            model = models[arm]
            zgrid = (grid - np.asarray(model["train_mean"])) / np.asarray(model["train_std"])
            region = cdist(zgrid, np.asarray(model["medoids_standardized"])).argmin(axis=1)
            if arm == "overlap":
                region = np.asarray([rv_overlap_map[int(v)] for v in region])
            region = region.reshape(xx.shape)
            ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5],
                        colors=[colors[0], colors[1]], alpha=0.16)
            ax.contour(xx, yy, region, levels=[0.5], colors="#374151", linewidths=1.0)
            for rv_class in (0, 1):
                for w1_class in (0, 1):
                    mask = ((rv_labels_by_arm[arm] == rv_class) &
                            (w1_labels_by_arm[arm] == w1_class))
                    ax.scatter(point[mask, 0], point[mask, 1], c=colors[rv_class],
                               marker=markers[w1_class], s=17, alpha=0.68,
                               edgecolors="white", linewidths=0.25)
            med = np.asarray(model["medoids_raw_rv"])
            for class_id, xy in enumerate(med):
                shown = class_id if arm == "nonoverlap" else rv_overlap_map[class_id]
                ax.scatter(xy[0], xy[1], marker="X", s=115, c=colors[shown],
                           edgecolor="white", linewidth=0.8, zorder=5)
            ax.set_title(f"{unit}: {arm} training")
            ax.set_xlabel("R")
            ax.grid(alpha=0.15)
        axes[0].set_ylabel("V")
        legend = [
            Line2D([], [], marker="o", linestyle="none", markerfacecolor=colors[0],
                   markeredgecolor="white", label="R/V class 0"),
            Line2D([], [], marker="o", linestyle="none", markerfacecolor=colors[1],
                   markeredgecolor="white", label="R/V class 1"),
            Line2D([], [], marker=markers[0], linestyle="none", markerfacecolor="#777777",
                   markeredgecolor="white", label="W1 class 0"),
            Line2D([], [], marker=markers[1], linestyle="none", markerfacecolor="#777777",
                   markeredgecolor="white", label="W1 class 1"),
        ]
        fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False)
        fig.suptitle("Same fold-0 rolling windows; color = R/V class, shape = W1 class\n"
                     "Class IDs aligned across arms on the primary non-overlap test")
        fig.tight_layout(rect=[0, 0.12, 1, 0.88])
        path = output_dir / f"cv_fold0_{unit}_rolling_rv_with_w1_classes.png"
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
