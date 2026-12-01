"""Evaluate two frozen CLIP rankers on identical CIRCO queries and candidates."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from .circo import RANKS, average_precision, load, save
from .clip import MODEL, REVISION
from .clip_accuracy import BOOTSTRAP_SEED, paired_comparison, split_queries
from .clip_ranking import RANKERS, TRAINED_RANKER
from .retrieval import RetrievalEngine


def compare(engines, rows, relative_only):
    previous, candidate = engines
    all_aps = {name: [] for name in engines}
    all_times = {name: [] for name in engines}
    cases = []
    available_ids = set(engines[previous].ids)
    for row in rows:
        text = row["relative_caption"] if relative_only else f"{row['shared_concept']} {row['relative_caption']}"
        relevant = set(map(str, row["gt_img_ids"]))
        if not relevant or not relevant <= available_ids:
            raise ValueError(f"验证查询 {row['id']} 的相关图不完整。")
        case = {"id": row["id"]}
        for name, engine in engines.items():
            start = perf_counter()
            hits = engine.search(text=text, ref_id=row["reference_img_id"], mode="combined", limit=50,
                                 exclude_reference=False)
            all_times[name].append((perf_counter() - start) * 1000)
            ranked = [hit["id"] for hit in hits]
            aps = [average_precision(ranked, relevant, k) for k in RANKS]
            all_aps[name].append(aps)
            case[name] = round(aps[1], 6)
        cases.append(case)
    summary = {}
    for name, scores in all_aps.items():
        totals = np.mean(scores, axis=0)
        summary[name] = {f"mAP@{k}": round(float(score), 6) for k, score in zip(RANKS, totals)}
        summary[name].update(mean_ms=round(float(np.mean(all_times[name])), 3),
                             p95_ms=round(float(np.percentile(all_times[name], 95)), 3))
    old, new = (np.asarray(all_aps[key])[:, 1] for key in (previous, candidate))
    change = "trained_minus_v2" if candidate == TRAINED_RANKER else "v2_minus_v1"
    return {"queries": len(rows), "metrics": summary,
            change: paired_comparison(new, old), "per_query_AP@10": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=("development", "holdout", "both"), default="both")
    parser.add_argument("--relative-only", action="store_true", help="omit the official shared_concept")
    parser.add_argument("--composition-model", type=Path, help="compare this trained adapter to contrastive-v2")
    args = parser.parse_args()
    splits = split_queries(load(args.data / "annotations/val.json"))
    catalog = load(args.index_dir / "catalog.json")
    images = args.data / "COCO2017_unlabeled/unlabeled2017"
    index = args.index_dir / "clip.npz"
    if args.composition_model:
        engines = {"contrastive-v2": RetrievalEngine(catalog, images, index, clip_ranker="contrastive-v2"),
                   TRAINED_RANKER: RetrievalEngine(catalog, images, index, composition_model=args.composition_model)}
    else:
        engines = {name: RetrievalEngine(catalog, images, index, clip_ranker=name) for name in RANKERS}
    ids = {int(row["id"]) for row in catalog}
    info = load(args.data / "COCO2017_unlabeled/annotations/image_info_unlabeled2017.json")
    full_ids = {row["id"] for row in info["images"]}
    encoded_ids = ",".join(map(str, sorted(ids))).encode()
    results = {
        "dataset": "CIRCO validation", "candidates": len(ids), "full_gallery": ids == full_ids,
        "candidate_ids_sha256": hashlib.sha256(encoded_ids).hexdigest(),
        "model": MODEL, "revision": REVISION, "candidate_reference_included": True,
        "query": "relative_caption" if args.relative_only else "shared_concept + space + relative_caption",
        "split": "Sort query IDs by SHA256('tutu-accuracy-v1:' + decimal ID); first 110 development, rest holdout.",
        "bootstrap": {"unit": "query", "replicates": 10000, "seed": BOOTSTRAP_SEED,
                      "statistic": "paired AP@10 change, percentile interval"},
    }
    if args.composition_model:
        results["composition_model_sha256"] = hashlib.sha256(args.composition_model.read_bytes()).hexdigest()
    for name, rows in splits.items():
        if args.split in ("both", name):
            results[name] = compare(engines, rows, args.relative_only)
            print(name, results[name]["metrics"], flush=True)
    save(results, args.output)


if __name__ == "__main__":
    main()
