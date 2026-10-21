"""Sequence-local contracts for future HFT MICRO preprocessing modules.

This module deliberately has no estimator or training backend.  It makes the
train-only fit boundary and causal sequence transform explicit before future
feature families are implemented.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class SequenceContext:
    seq_ix: int
    step_in_seq: np.ndarray


class FeatureModule(Protocol):
    """A fitted module must transform each independent sequence causally."""
    module_id: str

    def fit(self, train_sequences: list[np.ndarray]) -> dict[str, Any]: ...

    def transform(self, raw: np.ndarray, context: SequenceContext, fitted: dict[str, Any]) -> np.ndarray: ...

    def schema(self, fitted: dict[str, Any]) -> list[str]: ...


def causal_prefix_check(module: FeatureModule, raw: np.ndarray, context: SequenceContext, fitted: dict[str, Any], prefixes: tuple[int, ...] = (1, 17, 257, 2048)) -> None:
    """Fail if a module's output at a prefix depends on rows after that prefix."""
    full = module.transform(raw, context, fitted)
    if len(full) != len(raw):
        raise ValueError("module must emit one row per input row")
    for stop in prefixes:
        if stop >= len(raw):
            continue
        prefix_context = SequenceContext(context.seq_ix, context.step_in_seq[:stop])
        prefix = module.transform(raw[:stop], prefix_context, fitted)
        if prefix.shape != full[:stop].shape or not np.allclose(prefix, full[:stop], rtol=0.0, atol=1e-6, equal_nan=True):
            raise AssertionError(f"{module.module_id} violates causal prefix equivalence at {stop}")


def sequence_reset_check(module: FeatureModule, first: np.ndarray, second: np.ndarray, fitted: dict[str, Any]) -> None:
    """Fail if processing a preceding sequence changes the next sequence."""
    standalone = module.transform(second, SequenceContext(2, np.arange(len(second))), fitted)
    module.transform(first, SequenceContext(1, np.arange(len(first))), fitted)
    replayed = module.transform(second, SequenceContext(2, np.arange(len(second))), fitted)
    if standalone.shape != replayed.shape or not np.allclose(standalone, replayed, rtol=0.0, atol=1e-6, equal_nan=True):
        raise AssertionError(f"{module.module_id} leaks state across seq_ix")
