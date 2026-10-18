# HFT MICRO recovery

## Diagnosis

The principal confirmed cause is instruction truncation. The previous root
`AGENTS.md` was 80,248 bytes, exceeding the 32 KiB default project-document
budget by itself. A real Codex run reported that its root project document was
truncated at 32,768 bytes. Global instructions are a further 14,918 bytes of
session context; the available log does not establish whether they consume this
same project-document budget.

This combined with unnecessary mandatory preflight creates a failure pattern:
the agent begins discovery, encounters an irrelevant missing local reference,
and ends the turn before the delegated implementation. HFT MICRO logs also show
one context compaction after roughly 125.6M cumulative input tokens; compaction
is a contributing risk for the long legacy thread, not proof that it caused the
initial stop. The separate runtime issue is real: `py -3` works in the host
shell but was unavailable inside a Codex workspace-write sandbox.

## Applied fix and evidence

The root `AGENTS.md` is now a 6,9 KiB bootstrap: it retains PROCESS-01/02,
SAFE-01…10, integration, experiment, protected-data, testing, and artifact
requirements, but defers examples and workspace detail to
`docs/PROJECT_WORKFLOW.md`.

On the same Codex version (`0.163.0-alpha.10.2`), model
`gpt-5.6-terra`, Medium effort, and workspace-write sandbox:

- the old 80 KiB instruction condition stopped after preflight; independent
  verifier failed;
- the short bootstrap repaired the deliberate defect, ran test and verifier in
  one turn; independent verifier passed.

This small A/B does not guarantee a full Wave 5 run. It establishes that the
observed early-stop behavior is reproducible under the oversized instruction
condition and disappears in this controlled task after the bootstrap fix.

## Next MICRO session

Start a new session in the existing `codex/hft-micro-wave5` worktree with
Medium effort. Give it one concise continuation request: inspect the existing
Wave 5 ledger and outputs, preserve completed artifacts, repair only the next
concrete blocker, then resume the next pending run. Do not paste historical
logs, the old full `AGENTS.md`, or a new research design into the prompt.

The minimal context is: current worktree/branch, the precise Wave 5 task,
`research/hft_micro/wave5_ledger.json`, the relevant runner/configuration,
the most recent stderr/stdout, and this document. For Python commands, first
verify the agent-visible executable (`Get-Command python`, `py`, and `uv`); if
none is usable, record that concrete sandbox/runtime blocker rather than
claiming model failure.

## Resuming Wave 5 safely

Do not recreate Wave 1–4. In the current MICRO worktree, read the ledger and
verify any saved checkpoint, predictions, metrics and manifests before acting.
Skip only runs whose required artifacts independently validate; resume a
pending/failed run from its declared checkpoint or the next independent task.
Never access protected holdout, overwrite artifacts, start parallel GPU runs,
or treat an agent message as evidence of a finished experiment.

## Regression signs

The fault has returned if a new agent warns that project instructions are
truncated, repeatedly reads unrelated large guidance, stops after a progress
message, or cannot name a concrete missing runtime executable. In that case,
capture the agent-visible error and verify the root bootstrap size before
changing model effort. High effort is not the primary remedy; use it only for a
specific difficult engineering decision after the compact bootstrap and runtime
path are verified.
