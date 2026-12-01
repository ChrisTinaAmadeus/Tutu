"""Replay the three CIRCO v2 development sweeps on one of the recorded galleries."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
from pathlib import Path
import re

import numpy as np

from tutu.circo import average_precision, load, save
from tutu.clip import unit
from tutu.clip_accuracy import split_queries, top, zscore
from tutu.clip_ranking import calibrated_mix, combined_clip_scores
from tutu.retrieval import RetrievalEngine


REMOVED_PHRASE = re.compile(
    r"\b(?:instead of|rather than|without|no longer|does not (?:show|have|include)|"
    r"(?:has|have|shows?|contains?) no|there (?:is|are) no)\s+([^,.!?;]+?)"
    r"(?=\s+(?:and|but|with|while|whereas)\b|[,;.!?]|$)", re.I,
)
POOL_NAMES = {
    "9f4ba7eb2d99c6f1c2dc4ec467162171c5e275c71cedaad845904038c4c47f77": "circo-dev",
    "39843deb210235baa2f82f7207985e826815cfc7a9d32bcf306589a7cb7da588": "circo-accuracy-2048",
}


def visual_spaces(gallery):
    centered = gallery - gallery.mean(axis=0)
    axes, values, _ = np.linalg.svd(centered.T @ centered / len(gallery), hermitian=True)
    leading = axes[:, :10]
    return {
        "raw": gallery,
        "center": unit(centered),
        "shrink": unit(centered - (centered @ leading) @ leading.T * 0.5),
        "whiten": unit((centered @ axes) / np.maximum(values, values.mean() * 0.1) ** 0.25),
    }


def feedback(gallery, ref_position, text_scores, count=3, temperature=None):
    visual = gallery @ gallery[ref_position]
    initial = calibrated_mix(text_scores, visual)
    selection = np.where(visual >= 1 - 1e-6, -np.inf, initial)
    chosen = top(selection, count)
    if temperature is None:
        weights = np.full(count, 1 / count, dtype=np.float32)
    else:
        logits = selection[chosen] / (max(initial.std(), 1e-8) * temperature)
        weights = np.exp(logits - logits.max())
        weights /= weights.sum()
    return calibrated_mix(text_scores, gallery @ (weights @ gallery[chosen]))


def individual_changes(spaces, mean_scores, position, query, embed):
    gallery = spaces["raw"]
    raw = embed(query)
    text_scores = gallery @ raw
    visual = gallery @ gallery[position]
    baseline = combined_clip_scores(gallery, gallery[position], raw, position)
    yield "v1", baseline
    for label, space in spaces.items():
        yield "repr_" + label, feedback(space, position, text_scores)

    shortened = embed(" ".join(REMOVED_PHRASE.sub(" ", query).split()))
    for strength in (0, .5, 1):
        target = unit(shortened + strength * (shortened - raw))
        yield f"neg{strength}", feedback(gallery, position, gallery @ target)
    for label, template in (("photo", "a photo of {}"), ("showing", "A photograph showing {}.")):
        target = unit(raw + embed(template.format(query)))
        yield "prompt_" + label, feedback(gallery, position, gallery @ target)
    for label, phrase in (("one", "a photo"), ("many", "a photograph of something")):
        background = gallery @ embed(phrase)
        for strength in (.1, .25, .5, 1.):
            yield f"neutral{label}-{strength}", feedback(gallery, position, text_scores - strength * background)
    for count in (3, 7, 15):
        for temp in (.25, .65, 1.5):
            yield f"soft{count}-{temp}", feedback(gallery, position, text_scores, count, temp)
    neighbors = top(visual, 33)[1:]
    vicinity = gallery @ unit(gallery[neighbors].mean(axis=0))
    for strength in (.1, .2, .35):
        yield f"anti-image-{strength}", zscore(baseline) - strength * zscore(visual)
        yield f"anti-neighbors-{strength}", zscore(baseline) - strength * zscore(vicinity)
    for strength in (.25, .5, 1.):
        yield f"center-text-{strength}", feedback(gallery, position, text_scores - strength * mean_scores)


def combinations(gallery, mean_scores, position, query, embed):
    raw = embed(query)
    yield "v1", combined_clip_scores(gallery, gallery[position], raw, position)
    visual = gallery @ gallery[position]
    neighbors = top(visual, 33)[1:]
    vicinity = zscore(gallery @ unit(gallery[neighbors].mean(axis=0)))
    neutral_prompts = ["a photo", "a photograph", "an image", "a picture"]
    neutral_mean = unit(np.mean([embed(p) for p in neutral_prompts], axis=0))
    for scale in (0, .25):
        for form, target in (("raw", raw), ("ensemble", unit(raw + embed("a photo of " + query)))):
            for neutral_name, neutral in (("none", None), ("single", embed("a photo")), ("mean", neutral_mean)):
                text = target if neutral is None else target - .5 * neutral
                scores = feedback(gallery, position, gallery @ text - scale * mean_scores)
                prefix = f"scale{scale}-{form}-{neutral_name}-pen"
                yield prefix + "0", scores
                yield prefix + "0.2", zscore(scores) - .2 * vicinity


def negative_feedback(gallery, mean_scores, position, query, embed):
    raw = embed(query)
    yield "v1", combined_clip_scores(gallery, gallery[position], raw, position)
    visual = gallery @ gallery[position]
    for scale in (0, .25):
        text_scores = gallery @ raw - scale * mean_scores
        initial = calibrated_mix(text_scores, visual)
        initial[position] = -np.inf
        seeds = top(initial, 3)
        similarity = gallery @ unit(gallery[seeds].mean(axis=0))
        for weight in (0, .5, 1):
            adjusted = similarity.copy()
            for i, seed in enumerate(seeds):
                other_center = unit(np.delete(gallery[seeds], i, axis=0).mean(axis=0))
                adjusted[seed] = (1 - weight) * similarity[seed] + weight * (gallery[seed] @ other_center)
            yield f"center{scale}-loo{weight}", calibrated_mix(text_scores, adjusted)
        for depth in (16, 40, 80):
            neighbors = top(visual, depth + 1)[1:]
            negative = neighbors[np.argsort(text_scores[neighbors], kind="stable")[:depth // 2]]
            opposing = gallery @ unit(gallery[negative].mean(axis=0))
            for weight in (.1, .25, .5):
                scores = calibrated_mix(text_scores, similarity - weight * opposing)
                yield f"center{scale}-contrast{depth}-{weight}", scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = split_queries(load(args.data / "annotations/val.json"))["development"]
    catalog = load(args.index_dir / "catalog.json")
    id_string = ",".join(map(str, sorted(int(row["id"]) for row in catalog)))
    pool_hash = hashlib.sha256(id_string.encode()).hexdigest()
    if pool_hash not in POOL_NAMES:
        parser.error("Use the recorded 1,377- or 3,169-image development gallery.")
    engine = RetrievalEngine(catalog, args.data / "COCO2017_unlabeled/unlabeled2017", args.index_dir / "clip.npz",
                             clip_ranker="feedback-v1")
    gallery = engine.visual
    ids = np.asarray(engine.ids, dtype=int)
    embed = lru_cache(maxsize=None)(engine.clip.text)
    spaces = visual_spaces(gallery)
    mean_scores = gallery @ gallery.mean(axis=0)
    results = {}
    for name, evaluate, inputs in (("single_change", individual_changes, spaces),
                                   ("combinations", combinations, gallery),
                                   ("negative_feedback", negative_feedback, gallery)):
        average_precisions = defaultdict(list)
        for row in rows:
            query = row["shared_concept"] + " " + row["relative_caption"]
            pos = engine.positions[str(row["reference_img_id"])]
            relevant = set(row["gt_img_ids"])
            for label, scores in evaluate(inputs, mean_scores, pos, query, embed):
                average_precisions[label].append(average_precision(ids[top(scores, 10)], relevant, 10))
        results[name] = {label: round(float(np.mean(aps)), 6) for label, aps in average_precisions.items()}
    save({"split": "development", "queries": len(rows), "pool": POOL_NAMES[pool_hash],
          "candidates": len(catalog), "mAP@10": results}, args.output)


if __name__ == "__main__":
    main()
