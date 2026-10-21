"""Stage 0 registry, causal gates, and train-role semantic diagnostics only."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from hft.utils import FEATURE_COLUMNS, TARGET_COLUMNS, WARMUP
from participants.bogdan.research.hft_micro.run_feature_matrix import (
    GROUPS, PRICE_GROUPS, SEED, SEQUENCE_LENGTH, VOLUME_GROUPS, dump_json,
    read_mapping, read_sequence, stable_order,
)


WAVES = {
    "wave_1": ("S01", "S02", "S04", "S07", "E01", "E02", "E05"),
    "wave_2": ("S03", "S05", "E03", "E04", "E06"),
    "wave_3": ("T01", "T02", "T03", "T05", "T06", "T09"),
    "wave_4": ("T04", "T07", "T08"),
    "wave_5": ("X01", "X02", "X03", "X04"),
    "wave_6": ("S06", "L01", "L02", "L03"),
}

# These are implementation contracts, not rewritten hypothesis formulations.
MODULE_PLAN = {
    "S01": ("order_statistics", "F2; independent price/volume side sets", "G01", "causal snapshot quantiles, sorted only within a modality"),
    "S02": ("concentration_gap_proxy", "F2; documented volume sides", "G01", "nonnegative volume gate else robust-rank fallback"),
    "S03": ("pair_geometry", "F2; train-only matching matrix", "G01", "match only if cross-sequence stability gate passes; random-match control"),
    "S04": ("latent_factors", "F2; train-only group PCA/SVD", "none", "fit bases on train rows; causal projections/residual norms"),
    "S05": ("spectral_graph", "F2; train-only delta dependency matrix", "G01,G02", "edge stability gate; fixed-graph and random-graph controls"),
    "S06": ("set_encoder", "F2; side tokens", "G01", "train-only frozen encoder; PCA-size control"),
    "S07": ("book_asymmetry", "F2; side-wise rank/quantile profiles", "G01", "no physical mid/spread unless G01 permits"),
    "E01": ("change_flow_proxy", "F2; group deltas", "G02", "train-only epsilon; observed-change naming"),
    "E02": ("event_age_burstiness", "F2; group update indicators", "G02", "causal counters/reset each sequence"),
    "E03": ("depletion_resiliency_proxy", "F2; volume aggregates", "G01,G02", "pre-shock state only; no future recovery"),
    "E04": ("trade_book_disagreement", "F2; trade and group changes", "G01,G02", "unsigned and both-sign variants; no aggressor claim"),
    "E05": ("surprise_score", "F2; train-only robust delta scale", "G02", "causal standardized shocks and coincident extremes"),
    "E06": ("decayed_excitation", "F2; declared event categories", "G02", "causal decay state; no physical-time claim"),
    "T01": ("long_history_summary", "F2; selected aggregates", "G03", "128/512/2048 causal summaries plus old-history placebo"),
    "T02": ("event_time", "F2; significant aggregate updates", "G02", "last-N updates and inter-event step counts"),
    "T03": ("online_regime", "F2; aggregate causal state", "G03", "online CUSUM/Page-Hinkley; train-only scales"),
    "T04": ("causal_path_signature", "F2; 2-6 aggregates", "G03", "left-window depth-2 terms; first-order control"),
    "T05": ("causal_wavelet_energy", "F2; aggregate changes", "G03", "left-aligned Haar energies; EMA/variance control"),
    "T06": ("causal_temporal_library", "F2; 4-8 aggregates", "G03", "bounded causal catch22-like subset and cost check"),
    "T07": ("causal_random_kernels", "F2; selected channels", "G03", "fixed dilated causal kernels; streaming-equivalence test"),
    "T08": ("causal_motifs", "F2; train-only motif bank", "G03", "past-window distance/recency; random motif control"),
    "T09": ("ordinal_recurrence", "F2; aggregate changes", "G03", "bounded causal ordinal patterns; no O(W^2) full plot"),
    "X01": ("causal_lead_lag", "F2; i1/i0 aggregate changes", "G02,G03", "one-sided lags and within-seq shuffled-i1 control"),
    "X02": ("conditional_interactions", "F2 plus predeclared family outputs", "G01,G02", "10-30 named interactions, no combinatorial sweep"),
    "X03": ("train_prototypes", "F2 causal embeddings", "G03", "train-only prototypes; no future/held-out neighbors"),
    "X04": ("adaptive_normalization", "F2; rolling aggregate scales", "G03", "past-only median/IQR or noise scale; retain raw/F2"),
    "L01": ("denoising_encoder", "raw 112 and side tokens", "G01", "train-only frozen encoder; PCA-size control"),
    "L02": ("contrastive_history_encoder", "past-only windows", "G03", "causal augmentations and past-only pooling"),
    "L03": ("compressed_temporal_dictionary", "F2", "G03", "fixed random projection + causal convolution; PCA control"),
}


def source_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_hypotheses(document: Path) -> dict[str, str]:
    text = document.read_text(encoding="utf-8")
    entries = re.findall(r"(?ms)^\*\*((?:S|E|T|X|L)\d{2})\s+—\s+.*?\*\*(.*?)(?=^\*\*(?:S|E|T|X|L)\d{2}\s+—|^## 3\.)", text)
    parsed = {identifier: f"**{identifier} —" + body for identifier, body in entries}
    if set(parsed) != set(MODULE_PLAN):
        raise ValueError(f"document hypothesis IDs differ: {sorted(parsed)}")
    return parsed


def build_registry(document: Path) -> dict[str, object]:
    formulations = parse_hypotheses(document)
    items = []
    for identifier in sorted(formulations):
        module, dependencies, gate, configuration = MODULE_PLAN[identifier]
        items.append({
            "id": identifier, "status": "planned_not_run", "original_document": document.name,
            "original_formulation": formulations[identifier], "source": "embedded in original formulation; external sources are hypotheses, not Connectome results",
            "feature_module": module, "dependencies": dependencies, "prerequisite_diagnostics": [] if gate == "none" else gate.split(","),
            "evaluation_schema": {"baseline": "CatBoost GPU + F2 B", "train": "512 sequences x 1024 nested rows", "dev": "fixed original 32 sequences", "metric": "exact Global Weighted Pearson + t0/t1 + aligned predictions + cluster bootstrap", "causality": "fit train-only; sequence-local transform; prefix and reset checks"},
            "configuration": configuration, "future_results": None,
        })
    return {"registry_version": "v1", "source_sha256": source_hash(document), "hypotheses": items}


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    a -= a.mean(); b -= b.mean(); denominator = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / denominator) if denominator > 1e-12 else 0.0


def groups() -> dict[str, np.ndarray]:
    return {
        "i0_bid_price": PRICE_GROUPS[0], "i0_ask_price": PRICE_GROUPS[1], "i1_bid_price": PRICE_GROUPS[2], "i1_ask_price": PRICE_GROUPS[3],
        "i0_bid_volume": VOLUME_GROUPS[0], "i0_ask_volume": VOLUME_GROUPS[1], "i1_bid_volume": VOLUME_GROUPS[2], "i1_ask_volume": VOLUME_GROUPS[3],
        "trade_price": np.asarray(GROUPS["trade"][:8]), "trade_volume": np.asarray(GROUPS["trade"][8:]), "auxiliary": np.asarray([FEATURE_COLUMNS.index(f"a{i}") for i in range(8)]),
    }


def g01(rows: list[np.ndarray]) -> dict[str, object]:
    output: dict[str, object] = {"diagnostic": "statistical geometry only; no physical-depth claim", "groups": {}}
    for name, indices in groups().items():
        values = np.concatenate([raw[:, indices] for raw in rows], axis=0)
        change = np.diff(values, axis=0)
        ranks = np.argsort(np.argsort(values, axis=1, kind="stable"), axis=1, kind="stable")
        pairs = [(left, right) for left in range(len(indices)) for right in range(left + 1, len(indices))]
        stable = [abs(float(np.mean(values[:, left] < values[:, right])) - .5) * 2 for left, right in pairs]
        output["groups"][name] = {
            "columns": [FEATURE_COLUMNS[index] for index in indices], "negative_share": float(np.mean(values < 0)), "zero_share": float(np.mean(values == 0)),
            "update_share": float(np.mean(change != 0)), "rank_change_share": float(np.mean(ranks[1:] != ranks[:-1])),
            "pair_order_stability_median": float(np.median(stable)) if stable else None, "pair_order_stability_min": float(np.min(stable)) if stable else None,
        }
    pairing = {}
    for side, p_index, v_index in zip(("i0_bid", "i0_ask", "i1_bid", "i1_ask"), PRICE_GROUPS, VOLUME_GROUPS):
        per_sequence = []
        for raw in rows:
            p, v = np.diff(raw[:, p_index], axis=0) != 0, np.diff(raw[:, v_index], axis=0) != 0
            per_sequence.append(np.asarray([[corr(p[:, left], v[:, right]) for right in range(11)] for left in range(11)]))
        average = np.mean(per_sequence, axis=0); winners = np.argmax(np.abs(average), axis=1)
        stability = np.mean([np.argmax(np.abs(matrix), axis=1) == winners for matrix in per_sequence])
        pairing[side] = {"mean_abs_update_correlation": float(np.mean(np.max(np.abs(average), axis=1))), "per_price_column_matching_stability": float(stability), "eligible_for_pair_features": bool(stability >= .75 and np.mean(np.max(np.abs(average), axis=1)) >= .20), "note": "statistical co-update association, not established price-volume pairing"}
    output["price_volume_pairing"] = pairing
    return output


def g02(rows: list[np.ndarray]) -> dict[str, object]:
    all_changes = np.concatenate([np.diff(raw, axis=0) for raw in rows], axis=0)
    changed = all_changes != 0; count = changed.sum(axis=1)
    event_groups = groups(); indicators = np.column_stack([changed[:, index].any(axis=1) for index in event_groups.values()])
    correlation = np.corrcoef(indicators.astype(np.float64), rowvar=False)
    histogram = np.bincount(count, minlength=len(FEATURE_COLUMNS) + 1)
    return {"rows": int(len(count)), "zero_change_share": float(np.mean(count == 0)), "changed_component_quantiles": {str(q): float(np.quantile(count, q)) for q in (.1, .5, .9, .99)}, "changed_component_histogram": histogram.tolist(), "event_groups": list(event_groups), "group_update_share": {name: float(indicators[:, position].mean()) for position, name in enumerate(event_groups)}, "group_update_indicator_correlation": correlation.tolist(), "interpretation": "simultaneous observed-column updates describe representation events; they do not identify orders, cancellations, or trade side"}


def aggregate_channels(raw: np.ndarray) -> np.ndarray:
    selected = groups()
    names = ("i0_bid_price", "i0_ask_price", "i1_bid_price", "i1_ask_price", "i0_bid_volume", "i0_ask_volume", "i1_bid_volume", "i1_ask_volume")
    return np.column_stack([raw[:, selected[name]].mean(axis=1) for name in names]).astype(np.float32)


def partial_correlations(rows: list[np.ndarray], targets: list[np.ndarray], horizon: int, placebo: bool) -> dict[str, object]:
    controls, older, labels = [], [], []
    for sequence_number, (raw, target) in enumerate(zip(rows, targets)):
        signal = aggregate_channels(raw); change = np.vstack((np.zeros((1, signal.shape[1]), np.float32), np.diff(signal, axis=0)))
        cumulative = np.vstack((np.zeros((1, signal.shape[1]), np.float64), np.cumsum(change, axis=0, dtype=np.float64)))
        points = np.arange(max(WARMUP, horizon, 64), SEQUENCE_LENGTH, 16)
        old = (cumulative[points] - cumulative[points - horizon]) / horizon
        if placebo:
            old = old[np.random.default_rng(SEED + sequence_number).permutation(len(old))]
        near = np.concatenate([change[points - lag] for lag in (1, 4, 16, 64)], axis=1)
        controls.append(near); older.append(old); labels.append(target[points])
    control = np.concatenate(controls); old = np.concatenate(older); label = np.concatenate(labels)
    design = np.column_stack((np.ones(len(control)), control))
    residual_old = old - design @ np.linalg.lstsq(design, old, rcond=None)[0]
    residual_y = label - design @ np.linalg.lstsq(design, label, rcond=None)[0]
    values = np.asarray([[corr(residual_old[:, feature], residual_y[:, target]) for feature in range(residual_old.shape[1])] for target in range(2)])
    return {"horizon_steps": horizon, "placebo": placebo, "sampled_rows": int(len(control)), "mean_abs_partial_correlation": float(np.mean(np.abs(values))), "max_abs_partial_correlation": float(np.max(np.abs(values))), "per_target_mean_abs": [float(np.mean(np.abs(values[target]))) for target in range(2)], "note": "train-role diagnostic association conditional on four near changes, not a forecast result"}


def g03(rows: list[np.ndarray], targets: list[np.ndarray]) -> dict[str, object]:
    return {"diagnostic": "causal old-window summaries conditional on 1/4/16/64-step aggregate changes; target association is not model evidence", "horizons": [{"real": partial_correlations(rows, targets, horizon, False), "placebo_permuted_old_history": partial_correlations(rows, targets, horizon, True)} for horizon in (32, 128, 512, 2048)]}


def wave_manifest(registry: dict[str, object]) -> dict[str, object]:
    lookup = {entry["id"]: entry for entry in registry["hypotheses"]}
    return {"protocol": {"baseline": "hft-micro-f2-scaling-v1-b", "global_wp": 0.3641619403731434, "train": "512 x 1024", "dev": "original 32 sequences", "seed": SEED, "model": "unchanged CatBoost GPU + F2", "future_confirmation": "reserved untouched 128 train-role sequences"}, "waves": {wave: [{"id": identifier, "module": lookup[identifier]["feature_module"], "configuration": lookup[identifier]["configuration"], "dependencies": lookup[identifier]["dependencies"], "diagnostic_gate": lookup[identifier]["prerequisite_diagnostics"], "future_leakage_check": lookup[identifier]["evaluation_schema"]["causality"], "control": "F2 baseline; family-specific controls in configuration"} for identifier in identifiers] for wave, identifiers in WAVES.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--matrix", type=Path, required=True); parser.add_argument("--scaling", type=Path, required=True); parser.add_argument("--independent", type=Path, required=True); parser.add_argument("--document", type=Path, required=True); parser.add_argument("--output", type=Path, required=True); args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    registry = build_registry(args.document); dump_json(args.output / "hypothesis_registry.json", registry)
    matrix = json.loads((args.matrix / "experiment_manifest.json").read_text(encoding="utf-8")); scaling = json.loads((args.scaling / "experiment_manifest.json").read_text(encoding="utf-8")); independent = json.loads(args.independent.read_text(encoding="utf-8"))
    split = json.loads(Path(matrix["split"]).read_text(encoding="utf-8")); used = set(matrix["train_sequence_ids"]) | set(matrix["dev_sequence_ids"]) | set(independent["sequence_ids"])
    for run in scaling["runs"].values(): used.update(run["train_sequence_ids"])
    reserve = stable_order([int(identifier) for identifier in split["train"] if int(identifier) not in used], "preprocessing-stage0-reserve")[:128]
    if len(reserve) != 128 or used & set(reserve): raise ValueError("cannot reserve 128 unseen train-role sequences")
    diagnostic_ids = stable_order([int(identifier) for identifier in scaling["runs"]["B"]["train_sequence_ids"]], "preprocessing-stage0-gates")[:32]
    manifest = {"stage": "preprocessing_research_stage0", "seed": SEED, "data": matrix["data"], "split": matrix["split"], "mapping": matrix["mapping"], "diagnostic_train_sequence_ids": diagnostic_ids, "reserved_future_confirmation_train_ids": reserve, "excluded": {"matrix_train": matrix["train_sequence_ids"], "dev": matrix["dev_sequence_ids"], "independent_64": independent["sequence_ids"], "scaling_train": scaling["runs"]["E"]["train_sequence_ids"]}, "selection_read": False, "protected_holdout_read": False, "baseline": "CatBoost GPU + F2 B, Global WP 0.3641619403731434"}
    dump_json(args.output / "stage0_manifest.json", manifest); dump_json(args.output / "wave_manifest.json", wave_manifest(registry))
    parquet, mapping = pq.ParquetFile(matrix["data"]), read_mapping(Path(matrix["mapping"]))
    started = time.perf_counter(); raw_rows, targets = [], []
    for identifier in diagnostic_ids:
        _, raw, target = read_sequence(parquet, mapping[identifier]); raw_rows.append(raw); targets.append(target)
    diagnostics = {"g01": g01(raw_rows), "g02": g02(raw_rows), "g03": g03(raw_rows, targets), "sequence_count": len(diagnostic_ids), "rows_per_sequence": SEQUENCE_LENGTH, "elapsed_seconds": time.perf_counter() - started, "constraints": "All diagnostics use train-role rows only; association is not physical or predictive proof."}
    dump_json(args.output / "diagnostics.json", diagnostics)
    with (args.output / "registry_states.jsonl").open("a", encoding="utf-8") as stream:
        for entry in registry["hypotheses"]: stream.write(json.dumps({"id": entry["id"], "status": entry["status"], "result": None}, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
