# Combined A/B: frozen A-192 vs B-252

`B-252` is the unchanged frozen tie-aware F2-192 feature set plus exactly
`RESID(8)`, `LEAD(8)`, `DETREND(4)`, canonical-v1 `BOCPD(12)`,
`R12/GROUP_PCA_VOLUME(12)`, and `R06/GROUP_PCA_PRICE(16)`.  The resulting
ordered schema has 252 unique columns.  `R11/MICRO4_EVENTS(24)` is deliberately
not present.

The six models retain the existing 300-tree hyperparameters, seeds, train
replicas, 32 dev sequences, warm-up 99, and canonical global weighted Pearson.
A is frozen: the saved A models and their predictions were reused rather than
trained again.  Each B prediction was written as `(636832, 2)` and independently
rescored from disk.

| Model | Replica | A-192 WP | B-252 WP | B t0 | B t1 | B − A |
|---|---:|---:|---:|---:|---:|---:|
| CatBoost MultiRMSE | 1 | 0.394329110280 | 0.400186439255 | 0.402651655539 | 0.397721222971 | +0.005857328975 |
| CatBoost MultiRMSE | 2 | 0.402199295928 | 0.400119025359 | 0.406496311696 | 0.393741739023 | -0.002080270569 |
| CatBoost MultiRMSE | 3 | 0.407025460452 | 0.402912982590 | 0.400791289101 | 0.405034676079 | -0.004112477862 |
| XGBoost multi_output_tree | 1 | 0.406318484923 | 0.407020769219 | 0.405995103576 | 0.408046434862 | +0.000702284296 |
| XGBoost multi_output_tree | 2 | 0.408994173001 | 0.408043446633 | 0.419453575898 | 0.396633317367 | -0.000950726368 |
| XGBoost multi_output_tree | 3 | 0.409828694331 | 0.414313160408 | 0.414748494768 | 0.413877826047 | +0.004484466077 |

| Model | mean A-192 WP | mean B-252 WP | mean paired B − A |
|---|---:|---:|---:|
| CatBoost | 0.401184622220 | 0.401072815735 | -0.000111806485 |
| XGBoost | 0.408380450751 | 0.409792458753 | +0.001412008002 |

Full CPU inference includes feature generation and prediction across all 32 dev
sequences.  CatBoost took 63.82–64.49 seconds (9,875–9,979 rows/s), while
XGBoost took 66.95–67.17 seconds (9,481–9,513 rows/s).  Model-level timings,
model sizes, p50/p95/max sequence latency, ordered schemas, train-only parameter
hashes, predictions, and feature/family importance are retained in the ignored
local run directory `outputs/feature_ab_36_combo_b252/`.  The command
`finalize_combo_b252.py` recreates its CSV summary and report from those saved
artifacts.

CatBoost importance is `PredictionValuesChange`; XGBoost importance is the
persisted native tree split count.  The correction of R06/R11/R12 identity is
recorded in `R06_R11_CORRECTION.md`; it does not change prior single-family
metrics.
