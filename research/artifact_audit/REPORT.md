# HFT MICRO `.f32` audit

Snapshot: `2026-10-17T08:12:23.363458+00:00`.
Scanned root: `C:\Users\79170\.codex\worktrees\hft-micro-baselines\wunder-connectome\outputs\hft_micro`.

This is a read-only inventory. `ACTIVE` comes from observed command-line paths; absence of an open handle is not proof that a matrix is disposable.

| Classification | Wave/output | Files | GiB |
|---|---:|---:|---:|
| ACTIVE | f2_scaling_v1 | 10 | 14.50 |
| ACTIVE | wave4_combined_v1 | 24 | 18.86 |
| RESUMABLE | — | 0 | 0.00 |
| SAFE_TO_DELETE | — | 0 | 0.00 |
| NEEDS_REVIEW | wave1_v1 | 28 | 21.16 |
| NEEDS_REVIEW | wave2_v1 | 32 | 23.89 |
| NEEDS_REVIEW | wave3_v1 | 12 | 8.91 |

## Cleanup decision

No current `.f32` file is listed as `SAFE_TO_DELETE`. The active Wave 4 command reads `feature_matrix_v2` and `f2_scaling_v1` and writes `wave4_combined_v1`. The remaining files lack an approved proof that they are not a resumable input, so they remain `NEEDS_REVIEW`.

## Root cause and minimal follow-up

Storage grows from persistent float32 memmaps in `prepared/` directories. Wave 4 removes completed prepared data. Older waves and interrupted runs retain it. After this job completes, add a shared helper: write completion metadata and remove only the run's regenerable matrices after prediction, checkpoint, metrics and provenance are verified. Do not retrofit or alter the active runner in this audit.

Detailed entries are in `f32_inventory.json` and `f32_inventory.csv`.

## Observed processes

- PID `22336` started `2026-10-17T10:39:13.803496+03:00`: `"C:\Users\79170\.codex\worktrees\hft-micro-baselines\wunder-connectome\.venv-catboost-preflight\Scripts\python.exe" -m research.hft_micro.run_wave4_combined --matrix C:\Users\79170\.codex\worktrees\hft-micro-baselines\wunder-connectome\outputs\hft_micro\feature_matrix_v2 --scaling C:\Users\79170\.codex\worktrees\hft-micro-baselines\wunder-connectome\outputs\hft_micro\f2_scaling_v1 --output C:\Users\79170\.codex\worktrees\hft-micro-baselines\wunder-connectome\outputs\hft_micro\wave4_combined_v1`
- PID `10300` started `2026-10-17T10:39:13.878538+03:00`: `C:\Users\79170\AppData\Local\Programs\Python\Python310\python.exe -m research.hft_micro.run_wave4_combined --matrix C:\Users\79170\.codex\worktrees\hft-micro-baselines\wunder-connectome\outputs\hft_micro\feature_matrix_v2 --scaling C:\Users\79170\.codex\worktrees\hft-micro-baselines\wunder-connectome\outputs\hft_micro\f2_scaling_v1 --output C:\Users\79170\.codex\worktrees\hft-micro-baselines\wunder-connectome\outputs\hft_micro\wave4_combined_v1`
