"""Paired evaluation of the original and calibrated CLIP rankers on CIRCO val."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from .circo import RANKS, average_precision, load, save
from .clip import MODEL, REVISION, unit
from .clip_ranking import FEEDBACK_IMAGES, VISUAL_WEIGHT, calibrated_mix, combined_clip_scores
from .retrieval import RetrievalEngine

SPLIT_PREFIX = "tutu-accuracy-v1:"
BOOTSTRAP_SEED = 20261201


def split_queries(rows):
    if len(rows) != 220 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("该实验需要 CIRCO 的 220 条不同验证查询。")
    ordered = sorted(rows, key=lambda r: hashlib.sha256(f"{SPLIT_PREFIX}{r['id']}".encode()).digest())
    return {"development": ordered[:110], "holdout": ordered[110:]}


def top(scores, count):
    return np.argsort(-scores, kind="stable")[:count]


def zscore(scores):
    return (scores - scores.mean()) / max(float(scores.std()), 1e-6)


def development_candidates(gallery, text_scores, image_scores, position):
    """Exact families explored on development queries, never swept on holdout."""
    text = zscore(text_scores)
    image = zscore(image_scores)
    for w in (0.2, 0.35, 0.5):
        yield f"standardized-image{w}", (1 - w) * text + w * image

    def visual_feedback(indices):
        return zscore(gallery @ unit(gallery[indices].mean(axis=0)))

    for w in (0, 0.2, 0.35):
        initial = (1 - w) * text + w * image
        for k in (3, 5, 10):
            feedback = visual_feedback(top(initial, k))
            for f in (0.25, 0.5):
                yield f"expand-initial-image{w}-k{k}-feedback{f}", (1 - f) * initial + f * feedback

    available = image.copy()
    available[position] = -np.inf
    for k in (3, 5, 10):
        feedback = visual_feedback(top(available, k))
        for w in (0.2, 0.35, 0.5):
            yield f"nearest-images-k{k}-feedback{w}", (1 - w) * text + w * feedback

    for depth in (10, 25, 50):
        neighbors = top(available, depth)
        for k in (3, 5):
            feedback = visual_feedback(neighbors[top(text[neighbors], k)])
            for w in (0.2, 0.35):
                yield f"text-within-neighbors{depth}-k{k}-feedback{w}", (1 - w) * text + w * feedback

    for w in (0.2, 0.35, 0.5):
        initial = (1 - w) * text + w * image
        initial[position] = -np.inf
        for k in (3, 5):
            feedback = visual_feedback(top(initial, k))
            for f in (0.2, 0.35):
                yield f"joint-seeds-image{w}-k{k}-feedback{f}", (1 - f) * text + f * feedback


def paired_comparison(current, baseline):
    difference = np.asarray(current) - np.asarray(baseline)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = rng.choice(difference, (10000, len(difference)), replace=True).mean(axis=1)
    return {
        "delta_mAP@10": round(float(difference.mean()), 6),
        "paired_95pct_ci": np.quantile(samples, [0.025, 0.975]).round(6).tolist(),
        "wins": int((difference > 0).sum()), "ties": int((difference == 0).sum()),
        "losses": int((difference < 0).sum()),
    }


def compare(engine, rows, sweep=False):
    gallery = engine.visual
    ids = np.array(engine.ids, dtype=int)
    available = set(ids)
    scores_by_method = {}
    dev_search = {}
    scales = []
    per_query = []
    for row in rows:
        position = engine.positions[str(row["reference_img_id"])]
        ref = gallery[position]
        words = f"{row['shared_concept']} {row['relative_caption']}"
        text = engine.clip.text(words)
        text_scores, image_scores = gallery @ text, gallery @ ref
        ground_truth = set(row["gt_img_ids"])
        if not ground_truth or not ground_truth <= available:
            raise ValueError(f"查询 {row['id']} 缺少相关图。")
        # Text-only feedback ablation uses no reference image or reference ID.
        text_neighbors = top(text_scores, FEEDBACK_IMAGES)
        text_centroid = unit(gallery[text_neighbors].mean(axis=0))
        ranking_scores = {
            "text": text_scores,
            "image": image_scores,
            "original_combined": gallery @ unit(0.65 * text + 0.35 * ref),
            "text_only_feedback": calibrated_mix(text_scores, gallery @ text_centroid),
            "optimized_combined": combined_clip_scores(gallery, ref, text, position),
        }
        query_metrics = {"id": row["id"]}
        for name, scores in ranking_scores.items():
            ranked = ids[top(scores, 50)]
            values = [average_precision(ranked, ground_truth, k) for k in RANKS]
            scores_by_method.setdefault(name, []).append(values)
            query_metrics[name] = round(values[1], 6)
        per_query.append(query_metrics)
        scales.append((text_scores.std(), image_scores.std()))
        if sweep:
            for name, scores in development_candidates(gallery, text_scores, image_scores, position):
                ap = average_precision(ids[top(scores, 10)], ground_truth, 10)
                dev_search.setdefault(name, []).append(ap)
    by_method = {name: np.array(values) for name, values in scores_by_method.items()}
    summary = {
        "queries": len(rows),
        "metrics": {name: {f"mAP@{k}": round(float(value), 6) for k, value in zip(RANKS, values.mean(axis=0))}
                    for name, values in by_method.items()},
        "paired_comparisons": {
            f"optimized_minus_{name}": paired_comparison(by_method["optimized_combined"][:, 1], by_method[name][:, 1])
            for name in ("original_combined", "text", "text_only_feedback")
        },
        "mean_gallery_cosine_std": dict(zip(("text", "image"), np.mean(scales, axis=0).astype(float).round(6))),
        "per_query_AP@10": per_query,
    }
    if sweep:
        summary["development_grid_mAP@10"] = {
            name: round(float(np.mean(values)), 6) for name, values in dev_search.items()
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sweep", action="store_true", help="also reproduce the development-only grid")
    parser.add_argument("--split", choices=("development", "holdout", "both"), default="both",
                        help="use 'development' to tune without looking at holdout results")
    args = parser.parse_args()
    split = split_queries(load(args.data / "annotations/val.json"))
    engine = RetrievalEngine(load(args.index_dir / "catalog.json"), args.data / "COCO2017_unlabeled/unlabeled2017",
                             args.index_dir / "clip.npz")
    pool = ",".join(str(n) for n in sorted(map(int, engine.ids))).encode()
    result = {
        "dataset": "CIRCO validation", "candidates": len(engine.ids),
        "candidate_ids_sha256": hashlib.sha256(pool).hexdigest(),
        "model": MODEL, "revision": REVISION,
        "split": "Sort query IDs by SHA256('tutu-accuracy-v1:' + decimal ID); first 110 development, rest holdout.",
        "query": "shared_concept + space + relative_caption",
        "candidate_reference_included": True,
        "optimized": {"method": "calibrated visual feedback", "visual_weight": VISUAL_WEIGHT,
                      "feedback_images": FEEDBACK_IMAGES},
        "bootstrap": {"unit": "query", "replicates": 10000, "seed": BOOTSTRAP_SEED,
                      "statistic": "mean paired AP@10 difference; percentile interval"},
    }
    for name, rows in split.items():
        if args.split not in ("both", name):
            continue
        summary = compare(engine, rows, sweep=args.sweep and name == "development")
        result[name] = summary
        print(name, summary["metrics"], summary["paired_comparisons"], flush=True)
    save(result, args.output)


if __name__ == "__main__":
    main()
