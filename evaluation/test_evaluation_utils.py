# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import pandas as pd

from evaluation.evaluation_utils import calculate_scores


def _turns(*outcomes: str) -> pd.DataFrame:
    """Build one single-turn conversation per outcome: "correct", "miss" or "hallucination"."""
    rows = []
    for idx, outcome in enumerate(outcomes):
        is_correct = outcome == "correct"
        rows.append(
            {
                "session_id": f"session_{idx}",
                "turn_idx": 0,
                "is_exact_match": is_correct,
                "is_correct": is_correct,
                "is_miss": outcome == "miss",
                "is_semantically_correct": False,
            }
        )
    return pd.DataFrame(rows)


class TruthfulnessScoreTest(unittest.TestCase):
    def test_single_turn(self) -> None:
        for outcome, expected in (
            ("correct", 1.0),
            ("hallucination", -1.0),
            ("miss", 0.0),
        ):
            with self.subTest(outcome=outcome):
                scores = calculate_scores(_turns(outcome))
                self.assertEqual(scores["total"], 1.0)
                self.assertAlmostEqual(scores["truthfulness_score"], expected)

    def test_two_turns(self) -> None:
        for outcomes, expected in (
            (("correct", "correct"), 1.0),
            (("correct", "hallucination"), 0.0),
            (("correct", "miss"), 0.5),
            (("miss", "hallucination"), -0.5),
        ):
            with self.subTest(outcomes=outcomes):
                scores = calculate_scores(_turns(*outcomes))
                self.assertAlmostEqual(scores["truthfulness_score"], expected)


if __name__ == "__main__":
    unittest.main()
