import unittest
from unittest.mock import Mock

from tutu.circo import average_precision, evaluate


class CircoMetricsTests(unittest.TestCase):
    def test_all_ground_truths_and_rank_cutoff(self):
        # Three relevant images, only two retrieved at ranks 2 and 4.
        ranked = [9, 2, 8, 3, 7]
        relevant = {1, 2, 3}
        self.assertAlmostEqual(average_precision(ranked, relevant, 2), 0.5 / 2)
        self.assertAlmostEqual(average_precision(ranked, relevant, 5), (0.5 + 0.5) / 3)
        self.assertEqual(average_precision(ranked, relevant, 1), 0)

    def test_report_describes_the_actual_combined_rankers(self):
        engine = Mock(ids=["1"], clip_ranker="auto")
        engine.search.return_value = [{"id": "1", "score": 1.0}]
        row = {"id": 1, "shared_concept": "a dog", "relative_caption": "in the water",
               "reference_img_id": 1, "gt_img_ids": [1]}
        en = evaluate(engine, [row], {1})
        self.assertEqual(en["clip_ranker"], "contrastive-v2")
        self.assertEqual(en["combined_method"], "contrastive_visual_feedback")
        mixed = evaluate(engine, [row, dict(row, id=2, relative_caption="在水中")], {1})
        self.assertEqual(mixed["clip_ranker"], "mixed")
        self.assertEqual(mixed["combined_ranker_counts"], {"contrastive-v2": 1, "feedback-v1": 1})
