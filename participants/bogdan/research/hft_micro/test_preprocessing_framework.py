from __future__ import annotations

import unittest

import numpy as np

from participants.bogdan.research.hft_micro.preprocessing_framework import SequenceContext, causal_prefix_check, sequence_reset_check


class CausalDifference:
    module_id = "test_causal_difference"

    def fit(self, train_sequences): return {}
    def schema(self, fitted): return ["delta"]
    def transform(self, raw, context, fitted):
        output = np.zeros((len(raw), 1), dtype=np.float32)
        output[1:, 0] = raw[1:, 0] - raw[:-1, 0]
        return output


class FrameworkContractTests(unittest.TestCase):
    def test_causal_prefix_and_reset(self):
        module = CausalDifference(); fitted = module.fit([])
        first = np.arange(32, dtype=np.float32)[:, None]
        second = np.arange(32, 64, dtype=np.float32)[:, None]
        causal_prefix_check(module, second, SequenceContext(2, np.arange(len(second))), fitted)
        sequence_reset_check(module, first, second, fitted)


if __name__ == "__main__":
    unittest.main()
