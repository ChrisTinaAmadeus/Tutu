"""Composed CLIP ranking with query calibration and visual feedback."""
import re
import unicodedata

import numpy as np

from .clip import unit
from .ranking import top_indices

VISUAL_WEIGHT = 0.35
FEEDBACK_IMAGES = 3
RANKERS = ("feedback-v1", "contrastive-v2")
DEFAULT_RANKER = "auto"
TRAINED_RANKER = "trained-fusion"
RANKER_OPTIONS = (DEFAULT_RANKER, *RANKERS)


def ranker_for_text(config, text):
    """Use v2 for ASCII-letter queries; punctuation and digits do not determine the script."""
    if config not in (DEFAULT_RANKER, TRAINED_RANKER):
        return config
    letters = [ch for ch in unicodedata.normalize("NFC", text) if ch.isalpha()]
    if not letters or not all(ch.isascii() for ch in letters):
        return "feedback-v1"
    return TRAINED_RANKER if config == TRAINED_RANKER else "contrastive-v2"


class ContrastivePhotoQuery:
    """Remove generic photo/gallery directions before selecting visual feedback."""

    def __init__(self, encoder, gallery):
        self.encoder = encoder
        self.gallery_mean = gallery.mean(axis=0)
        self.neutral = {}

    def encode(self, words, raw):
        if re.search(r"[\u3400-\u9fff]", words):
            neutral, caption = "一张照片", "一张照片，" + words
        else:
            neutral, caption = "a photo", "a photo of " + words
        if neutral not in self.neutral:
            self.neutral[neutral] = self.encoder.text(neutral)
        specific = unit(raw + self.encoder.text(caption))
        return unit(specific - 0.5 * self.neutral[neutral] - 0.25 * self.gallery_mean)


def calibrated_mix(text_scores, image_scores, image_weight=VISUAL_WEIGHT):
    """Mix in standardized units, then preserve a weighted cosine score scale.

    Subtracting a per-query mean does not affect ranks. Dividing each channel by
    its standard deviation is equivalent to the convex weights used below.
    """
    text_scale = max(float(text_scores.std()), 1e-6)
    image_scale = max(float(image_scores.std()), 1e-6)
    visual = image_weight * text_scale
    linguistic = (1 - image_weight) * image_scale
    return (linguistic * text_scores + visual * image_scores) / (linguistic + visual)


def combined_clip_scores(gallery, reference, text, reference_position=None):
    text_scores = gallery @ text
    image_scores = gallery @ reference
    initial = calibrated_mix(text_scores, image_scores)

    # A known reference must not act as its own feedback. It still receives a
    # regular final score and is eligible for CIRCO evaluation.
    eligible = image_scores < 1 - 1e-6
    if reference_position is not None:
        eligible[reference_position] = False
    if np.count_nonzero(eligible) <= FEEDBACK_IMAGES:
        return initial

    selection = np.where(eligible, initial, -np.inf)
    positions = top_indices(selection, FEEDBACK_IMAGES)
    centroid = unit(gallery[positions].mean(axis=0))
    return calibrated_mix(text_scores, gallery @ centroid)
