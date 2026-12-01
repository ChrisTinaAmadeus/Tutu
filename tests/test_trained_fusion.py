import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.train_composition import (Split, calibration_partition, evaluate, fit_arrays, load_split,
                                     ridge_residual, sufficient_statistics)
from tutu.clip import REVISION, unit
from tutu.clip_ranking import combined_clip_scores
from tutu.trained_fusion import DIMENSION, prior, TrainedFusion


class TrainedFusionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6)
        n = 90
        images = unit(rng.normal(size=(n, DIMENSION)).astype("f"))
        refs = np.arange(n)
        targets = (refs + 3) % n
        text = unit(images[targets] + rng.normal(scale=.035, size=images.shape).astype("f"))
        self.split = Split(np.array([f"img{x}" for x in refs]), images, refs, targets, text, text.copy())
        self.neutral = unit(rng.normal(size=DIMENSION).astype("f"))

    def test_training_uses_disjoint_images_and_reduces_target_error(self):
        fit, calibration = calibration_partition("check", self.split)
        self.assertFalse(set(fit.image_ids) & set(calibration.image_ids))
        arrays = fit_arrays({"check": fit}, self.neutral)
        correction = ridge_residual(sufficient_statistics(arrays), 2.0)
        x, target = arrays["check"]
        self.assertLess(np.linalg.norm(target - prior(x) - x @ correction), np.linalg.norm(target - prior(x)))

    def test_saved_model_matches_offline_evaluation_and_excludes_reference(self):
        s = self.split
        model = TrainedFusion(np.zeros((2 * DIMENSION, DIMENSION), dtype="f"), .5, {"sources": ["x"]})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "adapter.npz"
            model.save(path)
            loaded = TrainedFusion.load(path)
        weights = (0, loaded.blend)
        ranks = evaluate(s, self.neutral, loaded.residual, weights)
        base = s.base_queries(self.neutral)
        for i in (0, 2):
            ref = s.references[i]
            old = combined_clip_scores(s.images, s.images[ref], base[i], ref)
            trained = loaded.scores(s.images, s.images[ref], base[i], s.images.mean(0), ref)
            for weight, scores in zip(weights, (old, trained)):
                order = np.argsort(-scores, kind="stable")
                expected = np.flatnonzero(order[order != ref] == s.targets[i])[0] + 1
                self.assertEqual(ranks[weight][i], expected)

    def test_training_cache_must_match_both_encoder_and_revision(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "wrong.npz"
            np.savez(path, model="another-clip", revision=REVISION)
            with self.assertRaisesRegex(ValueError, "matching Tutu CLIP model and revision"):
                load_split(path)
            np.savez(path, model="Xenova/clip-vit-base-patch32", revision="older-checkpoint")
            with self.assertRaisesRegex(ValueError, "matching Tutu CLIP model and revision"):
                load_split(path)

    def test_invalid_weight_shape_or_nonfinite_is_rejected(self):
        with self.assertRaises(ValueError):
            TrainedFusion(np.zeros((3, 3), dtype="f"), .5, {"sources": ["x"]})
        residual = np.zeros((1024, 512), dtype="f")
        residual[0, 0] = np.nan
        with self.assertRaises(ValueError):
            TrainedFusion(residual, .5, {"sources": ["x"]})
