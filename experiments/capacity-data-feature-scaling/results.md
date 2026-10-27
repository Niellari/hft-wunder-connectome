# Capacity × Data × Feature Scaling Study

## Verification

All 24 planned configurations have saved models and aligned predictions. Every artifact was independently rescored with the GlobalAccumulator-equivalent verifier on the immutable 32 dev sequences; the scalar scores exactly agree with the saved metrics. The original `D_M0_F1` attempts are excluded: both failed before a model existed due to GPU allocation. `D_M0_F1_retry2` restored the historical M0 CatBoost resource configuration and is the sole valid result for that cell.

## Global WP matrix

| Configuration | Global WP | Δ vs B/M0/F0 | retained trees t0/t1 |
|---|---:|---:|---:|
| B_M0_F0 | 0.364162 | +0.000000 | 268/496 |
| B_M0_F1 | 0.370092 | +0.005930 | 476/500 |
| B_M0_F2 | 0.371388 | +0.007226 | 388/496 |
| B_M0_F3 | 0.367545 | +0.003383 | 347/500 |
| B_M1_F0 | 0.375426 | +0.011264 | 315/596 |
| B_M1_F1 | 0.372364 | +0.008202 | 309/621 |
| B_M1_F2 | 0.379003 | +0.014841 | 703/490 |
| B_M1_F3 | 0.382494 | +0.018332 | 714/786 |
| D_M0_F0 | 0.368923 | +0.004761 | 455/492 |
| D_M0_F1 | 0.357620 | -0.006542 | 144/493 |
| D_M0_F2 | 0.367641 | +0.003479 | 315/492 |
| D_M0_F3 | 0.367720 | +0.003558 | 488/500 |
| D_M1_F0 | 0.386298 | +0.022137 | 950/674 |
| D_M1_F1 | 0.381896 | +0.017734 | 376/774 |
| D_M1_F2 | 0.386733 | +0.022571 | 943/522 |
| D_M1_F3 | 0.373469 | +0.009307 | 275/607 |
| E_M0_F0 | 0.354625 | -0.009537 | 498/500 |
| E_M0_F1 | 0.355877 | -0.008285 | 495/495 |
| E_M0_F2 | 0.355523 | -0.008639 | 498/497 |
| E_M0_F3 | 0.354776 | -0.009385 | 500/498 |
| E_M1_F0 | 0.370166 | +0.006004 | 567/1056 |
| E_M1_F1 | 0.358021 | -0.006141 | 135/743 |
| E_M1_F2 | 0.360081 | -0.004081 | 135/887 |
| E_M1_F3 | 0.368130 | +0.003968 | 452/928 |

## Inference

`bootstrap_comparisons.json` contains 1,000 paired sequence-cluster resamples for every feature contrast, capacity contrast, and capacity×feature difference-in-differences. These are development-set comparisons, so they quantify sampling variation across the fixed 32 sequences, not external generalization. There are 39 planned comparisons; unadjusted probabilities and intervals should not be treated as confirmatory after this many looks.

Positive 95% lower bounds occur in 5 comparisons. The main effect estimates and all interaction intervals are machine-readable in the accompanying JSON; no post-hoc feature/model variants were trained.

## Scope limitations

- All models use the same dev set for CatBoost early stopping, so model-selection optimism remains possible.
- Differences between B/D/E combine more train sequences and/or rows; they are not an isolated causal estimate of either dimension.
- GPU resource configuration is operational only; the documented model depth, tree budget, seed, data, feature definitions, and patience remain locked.
- No protected holdout or Wave 6 training was accessed.
