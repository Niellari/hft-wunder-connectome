# Project workflow reference

This reference expands the compact root `AGENTS.md`. It is intentionally not
part of automatic project bootstrap. Read the relevant section only when a task
needs it.

## Deciding whether a design cycle is needed

Run PROCESS-01 when a request introduces a shared model contract, changes a
public interface, reorganizes project configuration, or requires a choice
between materially different implementations. Inspect real callers, configs,
data schema, and tests first. State the compatibility plan and verification.

Do not restart the cycle for an agreed implementation, a one-field config
change, an explanation, or a local diagnosis. A complex task that the user has
delegated end-to-end may proceed after its design is recorded; seek a decision
only for a genuine strategic uncertainty, high risk, or scope expansion.

If a metric definition, data schema, ownership, or public contract cannot be
learned through reasonable read-only inspection, PROCESS-02 applies. Report
the exact missing source rather than designing a substitute.

## Git handoff procedure

Use a fresh thematic branch for shared code. Keep a component self-contained:
code, configuration/lockfile when applicable, a small test, and a factual
handoff note. Before importing a component, inspect the diff and public
contract, compare dependencies against current `origin/bogdanchik`, and run
the affected test. Resolve conflicts deliberately.

Use `git cherry-pick <commit>` for a complete candidate. For a single file,
inspect its source diff then use `git restore --source <ref> -- <path>` and
commit that scoped integration. Never use a whole experimental branch as a
file transport. A shared change reaches `origin/bogdanchik` only through the
allowed thematic branch/PR path; main remains protected.

## Participant workspace

`participants/<name>/` normally contains data references, notebooks,
`scripts/`, configs, submissions, a current `README.md`, and a dated
`CHANGELOG.md`. Keep executable experiment source/versioned config in Git;
keep datasets, weights, prediction arrays, and large caches outside Git.

`README.md` explains current status, required data/environment, commands, and
important artifacts. `CHANGELOG.md` records substantial additions, fixes,
results, or verified blockers with the date, configuration and provenance.

## Hydra configuration

Separate dataset, training, model-family base and model-version choices.
`model.yaml` selects groups; a family base supplies shared settings; a version
file only holds differences. Use explicit `_self_` and packages so composed
settings land in `cfg.model`. Preserve an existing public key unless a
SAFE-08 compatibility change was agreed.

## Notebook and artifact checks

A notebook that communicates a result has a short factual `## Вывод`: measured
metrics and limitations, or an honest statement that it was not executed.
Before presenting an experiment as complete, independently load its saved
predictions and recompute the metric. Preserve artifacts named by the
experiment policy before cleaning temporary matrices. An approval manifest must
list exact cache files; it never authorizes models, predictions, manifests,
datasets or source.

## Stop-report template

Use only when PROCESS-01/02 or a SAFE rule really blocks the affected work:

```text
!!! ВНИМАНИЕ !!! [<level> · <rule>]
Проблема: <specific issue>.
Факты: <checked paths, contract, or operation>.
Требование: <applicable rule>.
Статус: <affected work stopped>.
Для продолжения: <smallest required fact or approval>.
```

Do not stop unrelated, authorized work solely because a different area lacks
information.
