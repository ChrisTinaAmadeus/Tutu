import unittest

import numpy as np

from tutu.clip import unit
from tutu.clip_ranking import calibrated_mix, combined_clip_scores


class ClipRankingTests(unittest.TestCase):
    def test_calibration_has_the_same_order_as_zscore_fusion(self):
        text = np.array([.02, .09, .07, .035])
        image = np.array([.91, .24, .63, .29])
        expected = .65 * (text - text.mean()) / text.std() + .35 * (image - image.mean()) / image.std()
        actual = calibrated_mix(text, image)
        np.testing.assert_array_equal(np.argsort(actual), np.argsort(expected))
        self.assertTrue(np.all(np.abs(actual) <= 1))

    def test_reference_changes_feedback_without_removing_candidates(self):
        gallery = unit(np.random.default_rng(7).normal(size=(12, 6)).astype(np.float32))
        query = unit(np.ones(6, dtype=np.float32))
        scores = combined_clip_scores(gallery, gallery[0], query, 0)
        other = combined_clip_scores(gallery, gallery[3], query, 3)
        self.assertEqual(len(scores), len(gallery))
        self.assertTrue(np.isfinite(scores).all())
        self.assertFalse(np.array_equal(np.argsort(scores), np.argsort(other)))
        # An uploaded embedding identical to a known image has the same behavior.
        np.testing.assert_allclose(scores, combined_clip_scores(gallery, gallery[0], query))

    def test_tiny_or_constant_gallery_has_finite_scores(self):
        gallery = np.eye(3, dtype=np.float32)
        text = unit(np.array([.7, .15, .6], dtype=np.float32))
        expected = calibrated_mix(gallery @ text, gallery @ gallery[0])
        np.testing.assert_allclose(combined_clip_scores(gallery, gallery[0], text, 0), expected)
        flat = np.tile(gallery[0], (8, 1))
        self.assertTrue(np.isfinite(combined_clip_scores(flat, flat[0], text, 0)).all())


class ContrastivePhotoQueryTests(unittest.TestCase):
    def test_neutral_per_language_is_cached_and_the_index_stays_unchanged(self):
        from unittest.mock import Mock
        from tutu.clip_ranking import ContrastivePhotoQuery

        gallery = np.eye(3, dtype=np.float32)
        before = gallery.copy()
        raw = gallery[0]
        neutral = gallery[1]
        photo = gallery[2]
        encoder = Mock()
        encoder.text.side_effect = lambda phrase: neutral if phrase in ("a photo", "一张照片") else photo
        model = ContrastivePhotoQuery(encoder, gallery)
        expected = unit(unit(raw + photo) - 0.5 * neutral - 0.25 * gallery.mean(axis=0))
        for words in ["a bicycle", "two dogs", "一只小狗", "浅蓝色"]:
            np.testing.assert_allclose(model.encode(words, raw), expected)
        calls = [args.args[0] for args in encoder.text.call_args_list]
        self.assertEqual(calls.count("a photo"), 1)
        self.assertEqual(calls.count("一张照片"), 1)
        self.assertIn("a photo of two dogs", calls)
        self.assertIn("一张照片，浅蓝色", calls)
        np.testing.assert_array_equal(gallery, before)
