"""Materialize explicit implementation contracts; this does not run models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from participants.bogdan.research.hft_micro.run_feature_matrix import dump_json


# A contract is deliberately blocked when the research note admits materially
# different valid algorithms.  The listed alternatives must be resolved before
# an experiment is authorized; no candidate is silently selected here.
SPECS = {
    "S01": ("four price and four volume side sets of 11 anonymous columns", "quantiles, trimmed range, skew, train-quantile share, concentration; optional modality-local sort", "quantile levels; trim fraction; train quantile; sorted/invariant variant", "raw F2; unsorted order-statistics control", "LOB shape / Optiver adaptation"),
    "S02": ("documented bid/ask volume-like groups and price-like side sets", "top-k share, Gini/HHI/entropy or robust ranks; maximum order-statistic gap", "k; near-zero threshold; nonnegative-volume eligibility", "F2; rank-only fallback", "gap imbalance / Optiver size pressure"),
    "S03": ("within-side 11x11 price/volume co-update matrices", "Hungarian hard assignment or soft matching followed by pair features", "association statistic; stability threshold; hard vs soft matching", "random matching and original F2", "train-only matching proposal"),
    "S04": ("i0/i1 x side x price/volume train matrices or their deltas", "PCA, robust PCA, or sparse factors; projection, residual norm, unexplained variance", "rank; robust/sparse method; level vs delta; fit-row sampling", "same-dimensional random projection and raw F2", "latent factor representation"),
    "S05": ("train-only delta dependencies among selected anonymous columns", "partial-correlation or mutual-information graph; spectral/Laplacian contrasts", "edge estimator; sparsity; graph stability threshold; spectral rank", "prior graph mean and random graph", "HLOB information-filtering networks"),
    "S06": ("11 tokens per side, fixed ID, separated price/volume modalities", "DeepSets, Set Transformer, or cross-side attention frozen embedding", "encoder objective; width 16-64; token pairing policy; train epochs", "PCA same width and F2", "DeepSets / Set Transformer adaptation"),
    "S07": ("side-specific price/volume rank or quantile profiles", "quantile-to-quantile contrasts, tail/concentration/shock asymmetry", "profile quantiles; compatible-unit gate; robust scale", "F2; rank-only contrast", "book asymmetry hypothesis"),
    "E01": ("causal per-column/group deltas", "positive/negative counts and sums, sign imbalance by side", "noise-floor epsilon definition; group aggregation", "F2 and zero/random sign-flow control", "observed change-flow proxy"),
    "E02": ("causal significant-update indicators", "age since update, run lengths, window counts, Fano/burst measures", "significance threshold; windows k; aggregate definitions", "same windows on shuffled indicators", "point-process / Hawkes adaptation"),
    "E03": ("selected volume-like aggregates and past shock state", "causal depletion, pre-shock baseline, recovery-age proxy", "shock threshold; baseline estimator; repeated-shock policy", "random shock times and F2", "resiliency literature adaptation"),
    "E04": ("trade-like activity and aggregate price/shape changes", "absolute activity mismatch plus two sign hypotheses and persistence", "activity aggregate; sign variants; persistence horizons", "permuted trade history and F2", "absorption discussion adaptation"),
    "E05": ("price/volume delta groups", "train robust scale or conditional volatility -> surprise/rank/coincident-extreme scores", "MAD versus volatility model; clipping; extreme quantile; groups", "unstandardized F2 deltas and shuffled surprise", "relative surprise hypothesis"),
    "E06": ("declared observable event-type indicators", "causal exponentially decayed excitation states", "event taxonomy; decay constants or unsupervised fit; cross-pairs", "independent event streams and F2", "multivariate Hawkes adaptation"),
    "T01": ("causal aggregate histories", "128/512/2048 summaries with old-segment permutation diagnostic", "summary family; horizons; aggregate channels", "near F2 and permuted-old-history control", "effective-history hypothesis"),
    "T02": ("significant aggregate updates and their past indices", "last-N event values, event ages and inter-event step gaps", "significance threshold; N; selected aggregates", "same-dimensional row-history", "event-time representation"),
    "T03": ("causal aggregate changes/volatility", "Page-Hinkley, CUSUM, or causal two-regime state", "algorithm; thresholds; decay; train-only calibration", "fixed-regime/no-transition control", "BOCPD / regime TS adaptation"),
    "T04": ("2-6 declared aggregate causal channels", "depth-2 path signature or lead-lag ordered cross terms", "channels; window; signature basis; normalization", "first-order sums and contemporaneous products", "LOB signature / lead-lag signature"),
    "T05": ("causal aggregate change streams", "left-aligned Haar/wavelet packet signed coefficients and energies", "wavelet basis; scales 8-512; boundary convention", "EMA plus rolling variance same context", "causal wavelet adaptation"),
    "T06": ("4-8 declared aggregate signals", "bounded causal entropy/outlier/predictability library", "selected functions; windows; approximation; cost budget", "matched rolling moments", "catch22 / tsfresh adaptation"),
    "T07": ("8-16 selected causal derived channels", "fixed dilated random kernels with causal PPV/max/mean pooling", "kernel bank seed; dilation; length; pooling window", "same first-order channels and streaming-equivalence test", "MiniRocket adaptation"),
    "T08": ("train-only short history windows", "distance/recency to train motifs or shapelets", "motif selection; count 16-64; distance; normalization", "random motifs and nearest-neighbor control", "shapelet literature adaptation"),
    "T09": ("causal aggregate change windows", "ordinal-pattern entropy and bounded recurrence density", "embedding dimension; window; distance; recurrence approximation", "permuted-order and rolling-moment control", "pyts recurrence / complexity adaptation"),
    "X01": ("i1 and i0 causal aggregate changes", "one-sided cross-products/convolutions and relative-delay state", "aggregate channels; lags 1..64; weights; normalization", "within-sequence shuffled i1 history", "causal lead-lag hypothesis"),
    "X02": ("predeclared outputs of E/S/X modules", "10-30 named conditional products", "specific interaction list; clipping; scale", "main effects only", "conditional-regime hypothesis"),
    "X03": ("train-only causal temporal embeddings", "prototype distances/kernel weights/local regime ID", "embedding source; 32-128 prototypes; metric; fit sampling", "random prototypes and current-state-only", "Optiver nearest-neighbor adaptation"),
    "X04": ("past-only raw/F2 aggregate history", "rolling robust median/IQR or volatility/noise normalization", "window; median/IQR versus scale; clipping; zero-scale policy", "global normalization and F2", "adaptive normalization hypothesis"),
    "L01": ("112 raw features plus four side tokens", "masked-current reconstruction or next-observable-feature encoder, then frozen latent", "objective; masking; width; optimizer; epochs; latent size", "PCA same width and F2", "denoising/next-feature encoder"),
    "L02": ("past-only history windows with causal augmentations", "TS2Vec-like contrastive frozen embedding", "augmentations; encoder; window; pooling; latent size", "random encoder and PCA", "TS2Vec adaptation"),
    "L03": ("660-dimensional F2 history", "fixed random projection or PCA followed by causal convolutional dictionary", "projection width/seed; convolution kernels; pools; PCA control", "direct F2 and PCA compressed channels", "stochastic projection hypothesis"),
}


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--registry", type=Path, required=True); parser.add_argument("--output", type=Path, required=True); args = parser.parse_args()
    registry = json.loads(args.registry.read_text(encoding="utf-8")); ids = {entry["id"] for entry in registry["hypotheses"]}
    if ids != set(SPECS): raise ValueError("contract IDs must exactly match the 29-hypothesis registry")
    contracts = []
    for identifier in sorted(SPECS):
        inputs, transformation, unresolved, control, source = SPECS[identifier]
        contracts.append({
            "id": identifier, "status": "NEEDS_SPECIFICATION", "exact_inputs": inputs,
            "mathematical_transformation": "UNRESOLVED: " + transformation,
            "parameters_and_initial_values": "UNRESOLVED alternatives: " + unresolved + ". No arbitrary initial value fixed at Stage 0.",
            "causality_state_and_reset": "Each transform must use rows <= t only, run in sequence order, and allocate/reset all mutable state at every seq_ix boundary.",
            "train_statistics": "UNRESOLVED method-specific fit on permitted train rows only; serialize fitted state and apply it read-only to dev/test.",
            "output_schema_and_dimension": "UNRESOLVED until the alternatives above are approved; schema must be named and deterministic before training.",
            "control_experiment": control,
            "unit_tests": ["causal_prefix_check", "sequence_reset_check", "train-only-fit provenance", "schema/dimension determinism", "control alignment with F2 baseline"],
            "source_and_deviation": "Original formulation and cited sources are preserved in hft_connectome_preprocessing_research_v1.md. This is an adaptation contract, not a claim of exact reproduction: " + source + ".",
            "material_alternatives": unresolved,
            "approval_required_before_implementation": True,
        })
    dump_json(args.output, {"contract_version": "v1-stage0", "registry_source_sha256": registry["source_sha256"], "contracts": contracts})


if __name__ == "__main__":
    main()
