# Alfa Connectome: project bootstrap

This file is the mandatory, compact project contract for Codex. It complements
the inherited global instructions; it does not replace them. Read only the
referenced document that is relevant to the current task rather than loading
project history speculatively.

## Purpose and sources of truth

- Shared reusable code lives in `src/hft/`. Project research publication uses
  `experiments/` (one folder per reproducible experiment plus `runs.jsonl`)
  and `models/` (model
  descriptions). Participant areas remain suitable for isolated private work,
  but are not the canonical location for shared research materials.
- Treat verified code, real data, and the current task as authoritative when
  they conflict with prose. Never fabricate experiments, metrics, artifacts,
  or external status.
- Read `Termins.md` before writing code or reporting project terminology.
  `docs/experiment_policy.jsonl` governs full ML experiments.
- Read `docs/PROJECT_WORKFLOW.md` only when its detailed Git, workspace,
  configuration, notebook, or incident procedures apply.

## Start safely, then act

Before the first write, Git operation, or state-changing command, run:

```sh
git branch --show-current
git status --short
git diff --name-status
git diff --cached --name-status
```

Record pre-existing changes and preserve them. Identify the requested paths as
participant-owned, another participant's, or shared. Re-check the actual diff
before commit, the complete outgoing range before push, and the target before
merge. Read-only discovery is always allowed when relevant.

Do not turn this preflight into a stopping condition for a clearly delegated,
well-scoped task. Complete ordinary implementation, diagnosis, tests, artifact
collection, and reporting autonomously. Ask only for unavailable access, an
irreversible/costly choice, a strategic research decision, or a material scope
expansion.

## PROCESS-01 / PROCESS-02

Use the following cycle for a genuinely complex change: inspect the relevant
code, contracts, data/schema and consumers; compare material alternatives;
state the selected design and checks; implement; verify; report. A task is
complex only when it changes a public contract, architecture, multiple coupled
subsystems, or has a material unresolved design choice.

- **PROCESS-01 (critical):** stop only the affected implementation if required
  analysis or a significant decision is genuinely missing. A user-delegated
  end-to-end task with adequate boundaries does not need repeated design
  approval.
- **PROCESS-02 (blocker):** do not invent a data format, ownership decision,
  metric contract, or compatibility claim when the necessary facts remain
  unavailable after reasonable read-only checks. State the exact missing fact
  and request the smallest source of it.

Routine local fixes, explanation, diagnosis, and an already-agreed plan do not
restart this cycle. Do not substitute planning or a progress note for delivery.

## Ownership, Git, and integration

- **SAFE-01:** work in one unambiguous participant area without warning. If
  two participant areas are involved or ownership conflicts, do not write the
  disputed paths until ownership is established.
- **SAFE-02:** never push shared code or another participant's paths to
  `main`. No force-push or remote branch deletion without explicit approval.
- **SAFE-03:** shared paths (`src/hft/`, root configs/docs/tests, `AGENTS.md`,
  `Termins.md`, `.gitignore`, CI) require a thematic branch and PR, unless the
  user explicitly authorizes publication to `origin/bogdanchik`. Another
  participant's area also needs that owner's consent.
- **SAFE-04:** do not merge shared changes without documented team discussion.
- **SAFE-05:** stage explicit task paths only; never use broad `git add .`,
  `git add -A`, or `git commit -a`. Do not commit unrelated staged work.
- **SAFE-06/07:** the shared kernel must not import participant code; one
  participant may not depend on another participant's implementation without
  explicit ownership and an integration path.
- **SAFE-08/09:** preserve public contracts and lock compatible dependencies
  with their minimal verification. A breaking interface or shared dependency
  change needs the complex-change cycle and a scoped PR.
- **SAFE-10:** a notebook presented or committed as a result requires a
  factual `## Вывод`; do not label an unrun notebook as a completed result.
- `origin/bogdanchik` is the integration branch. Exchange a complete component
  via a reviewed commit and `git cherry-pick`; for one file inspect its diff,
  then use `git restore --source <ref> -- <path>`. Do not merge a whole
  experiment branch merely to obtain one file.

## Data, experiments, and artifacts

- **QUALITY-01:** use `uv` and the project's declared environment; do not
  casually change global tooling or shared dependencies.
- **QUALITY-02:** do not add datasets, weights, predictions, caches, or large
  generated artifacts to Git. Do not overwrite previous experiment artifacts.
- Full experiments must comply with `docs/experiment_policy.jsonl`:
  unique ID; best checkpoint; aligned dev predictions; configuration, data/code
  provenance and fitted preprocessing; training history; Global Weighted
  Pearson and both targets; independent rescore from saved predictions.
- Predictions and weights are outside Git. Temporary `.f32` caches are
  regenerable and may be cleaned only after all consumers finish, required
  artifacts verify, and an explicit approval manifest names each file.
- Keep split identities, leakage boundaries, causal availability, warm-up,
  metric masks/weights, and evaluation units intact. Do not access protected
  holdout unless the task explicitly authorizes it.
- A smoke/preflight is not a quality result. Save a short, factual completion
  record for material work; distinguish measured, inferred, and unknown.

## Quality and documentation

- **QUALITY-03:** every published experiment folder has one Russian `README.md`
  that explains the hypothesis, exact causal transformation, fixed protocol,
  measured results, controls and limits in terms understandable to an ML
  practitioner. `experiments/runs.jsonl` remains the machine-readable record.
  Keep it and model descriptions coherent; use existing `hft` components before
  duplicating code. Do not leave a duplicate participant publication tree after
  migration.
- **QUALITY-04:** use `Termins.md`: one batch is one `seq` of at most 20,000
  rows; a chunk is a contiguous part of that batch.
- **QUALITY-05:** compose new Hydra model configs through `defaults` and keep
  shared family/base/version settings separate; do not rename existing keys
  without SAFE-08.
- **QUALITY-06:** a notebook intended as a result needs a factual `## Вывод`
  section with a concise heading. An unrun notebook may say so honestly.

## Execution discipline

Use real inputs for a reduced end-to-end smoke before expensive computation.
For work expected to exceed 60 seconds, use the project's detached/resumable
mechanism and one verified in-chat follow-up when available; never duplicate a
running job. On a failure, identify the layer (task/agent, launcher,
environment, data, runtime, application) before retrying. Do not weaken
sandboxing, copy credentials, or use protected data to make a test pass.

When a safety rule requires a stop, report the rule ID, verified facts, exact
affected operation, and the smallest condition for resuming. Otherwise keep
working through the delegated result rather than ending after a preparatory
step.
