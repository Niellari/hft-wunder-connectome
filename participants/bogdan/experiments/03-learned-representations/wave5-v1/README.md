# Wave 5 closure

This compact publication is transcribed from the independently rescored Wave 5
closure at commit `7f109b3094c69aaa3314d467e14539fad8bc9963`. It covers sixteen
completed configurations on F2-B: deterministic X01–X04/L03 paths plus S06,
L01 and L02 encoder paths and their declared controls. Every listed result had
saved models, aligned dev predictions, metrics and exact independent
`GlobalAccumulator` rescore at closure.

The largest point estimate was X03_PCA (Global WP 0.369101), but its selected
status and the paired family-wise interval prevent a promotion claim. X04's
dynamic-versus-static contrast was suggestive but not robust; S06 and L01 did
not beat their PCA controls; L02 was below F2-B and inconclusive over frozen
random. The corrected X03 retry and isolated L01 retry are the only valid
versions; earlier X03 and L01 attempts are excluded, not treated as results.

The canonical machine-readable rows are in
[`registry/runs.jsonl`](../../../registry/runs.jsonl). Models and aligned NPZ
predictions remain local ignored artifacts and are intentionally not published.
