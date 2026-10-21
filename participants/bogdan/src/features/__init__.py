"""Compatibility access to the published causal feature implementations.

Historical implementations intentionally remain at ``participants/bogdan/research/hft_micro`` so
their published paths and old commands keep working.  New work may import a
named module through :func:`legacy_module`; no feature math is duplicated here.
"""

from importlib import import_module

LEGACY_FEATURE_MODULES = {
    "wave1": "participants.bogdan.research.hft_micro.wave1_features",
    "wave2": "participants.bogdan.research.hft_micro.wave2_features",
    "wave3": "participants.bogdan.research.hft_micro.wave3_features",
    "wave4": "participants.bogdan.research.hft_micro.wave4_features",
}


def legacy_module(name: str):
    """Return a published feature module by stable participant-facing name."""
    return import_module(LEGACY_FEATURE_MODULES[name])
