"""Time equivalent full-sort and partial-sort implementations on actual CLIP searches."""
import argparse
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tutu.circo import load, save
from tutu.clip_accuracy import split_queries
from tutu.ranking import top_indices
from tutu.retrieval import RetrievalEngine


def full_sort(scores, limit):
    return np.argsort(-scores, kind="stable")[:limit]


def timed_search(engine, row, select):
    with patch("tutu.retrieval.top_indices", select), patch("tutu.clip_ranking.top_indices", select):
        start = time.perf_counter()
        hits = engine.search(text=f"{row['shared_concept']} {row['relative_caption']}",
                             ref_id=row["reference_img_id"], mode="combined", limit=50, exclude_reference=False)
        elapsed_ms = (time.perf_counter() - start) * 1_000
    return hits, elapsed_ms


def benchmark(data, index):
    rows = split_queries(load(data / "annotations/val.json"))["holdout"]
    engine = RetrievalEngine(load(index / "catalog.json"), data / "COCO2017_unlabeled/unlabeled2017",
                             index / "clip.npz", clip_ranker="feedback-v1")
    selectors = (("full_sort", full_sort), ("top_k", top_indices))
    times = {key: [] for key, _ in selectors}
    for _, select in selectors:
        timed_search(engine, rows[0], select)
    for i, row in enumerate(rows):
        rankings = []
        for key, select in (reversed(selectors) if i % 2 else selectors):
            hits, elapsed = timed_search(engine, row, select)
            times[key].append(elapsed)
            rankings.append(hits)
        if rankings[0] != rankings[1]:
            raise ValueError(f"Scores or top-50 IDs differ on query {row['id']}")
    return {"candidates": len(engine.ids), "queries": len(rows), "split": "holdout", "ranker": engine.clip_ranker,
            "top_50_ids_and_scores_equal_for_all_queries": True, "alternating_run_order": True,
            "timing_scope": "query encoding, combined search and selection on CPU, excluding index load and HTTP",
            "milliseconds": {key: {"median": round(float(np.median(values)), 3),
                                   "p95": round(float(np.percentile(values, 95)), 3)}
                             for key, values in times.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = benchmark(args.data, args.index_dir)
    save(result, args.output)
    print(result)
