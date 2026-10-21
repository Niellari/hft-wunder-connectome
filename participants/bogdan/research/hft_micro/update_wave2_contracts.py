"""Apply only the user-approved Wave 2 contracts to the Stage 0 registry."""
from __future__ import annotations
import json
from pathlib import Path

APPROVED = {
"S03": ("F2 plus four side-local 11x11 binary-change Hungarian matchings, retaining only pairs with stability >= 0.70 and absolute correlation >= 0.30; product per retained pair plus four aggregates.", "train q75 change thresholds, 8 sequence blocks, thresholds 0.70/0.30, fixed seed-42 random-match control", "16 plus number of retained pairs; GATED_NOT_ELIGIBLE if zero"),
"S05": ("Eight 11-node change graphs: ridge 0.2 partial correlations, top-2 absolute neighbours per node, symmetric weighted graph; contrast, energy and three deterministic normalized-Laplacian projections.", "ridge=0.2, k=2; fixed seed-42 node-permutation control; disable projections for degenerate eigenvalues", "40"),
"E03": ("Four causal robust-scaled-volume medians; q99 signed shocks maintain polarity-local pre/post/amplitude state up to age 256.", "train median/scale and q99 absolute delta; cap=256", "20"),
"E04": ("Per-instrument causal trade and price activity, log-ratio, normalized difference, previous EMA-64 ratios, event/run/count; separate activity-only control.", "train activity scales, q90(A), q30(P), EMA span=64, run cap=64", "18; control=8"),
"E06": ("Twelve observed-update events at train q95, previous exponential states at periods 8/64/256, current events, declared compact within-instrument interactions.", "train scales/q95; periods [8,64,256]", "66"),
}
def main():
    path=Path("outputs/hft_micro/preprocessing_stage0_v1/implementation_contracts.json")
    data=json.loads(path.read_text(encoding="utf8"))
    for contract in data["contracts"]:
        if contract["id"] in APPROVED:
            math,params,dimension=APPROVED[contract["id"]]
            contract.update({"approval_required_before_implementation":False,"status":"IMPLEMENTED_WAVE2",
              "mathematical_transformation":math,"parameters_and_initial_values":params,
              "output_schema_and_dimension":dimension,
              "train_statistics":"Fit exclusively on Wave 2 fixed B train rows; serialize and apply read-only to dev.",
              "causality_state_and_reset":"Causal transform uses observations at or before t; mutable state is reallocated for each independent sequence.",
              "unit_tests":["causal prefix invariance","sequence reset/batch equivalence","train-only fit provenance","deterministic schema","F2 preservation","finite output"]})
    path.write_text(json.dumps(data,indent=2,sort_keys=True),encoding="utf8")
if __name__=="__main__": main()

