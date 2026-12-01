"""Index COCO, evaluate CIRCO validation, or export official test predictions."""
from __future__ import annotations

from collections import Counter

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from .clip import MODEL, REVISION, build_index, download_model
from .clip_ranking import FEEDBACK_IMAGES, RANKER_OPTIONS, TRAINED_RANKER, VISUAL_WEIGHT, ranker_for_text
from .retrieval import RetrievalEngine

RANKS = (5, 10, 25, 50)
MODES = ("text", "image", "combined")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def coco_items(root, pool):
    info = load(root / "COCO2017_unlabeled/annotations/image_info_unlabeled2017.json")
    licenses = {row["id"]: row for row in info.get("licenses", [])}
    allowed = set(load(pool)) if pool else None
    items = []
    for row in sorted(info["images"], key=lambda x: x["id"]):
        if allowed is not None and row["id"] not in allowed:
            continue
        license = licenses.get(row.get("license"), {})
        items.append({"id": str(row["id"]), "file": row["file_name"], "title": f"COCO {row['id']:012}",
                      "category": "COCO 2017", "width": row["width"], "height": row["height"], "tags": [],
                      "license": license.get("name", ""), "license_url": license.get("url", ""),
                      "source_url": row.get("flickr_url", "")})
    if allowed is not None and len(items) != len(allowed):
        raise ValueError("候选集包含在 COCO 元数据中找不到的图像。")
    return items


def average_precision(ranking, relevant, k):
    found, total = 0, 0.0
    if not relevant:
        raise ValueError("每个验证查询都必须有正例。")
    for rank, image_id in enumerate(ranking[:k], 1):
        if image_id in relevant:
            found += 1
            total += found / rank
    return total / min(len(relevant), k)


def query_text(row):
    return f"{row['shared_concept']} {row['relative_caption']}"


def lookup(engine, row, mode):
    start = time.perf_counter()
    # Both textual baselines get exactly the same public query wording.
    query = query_text(row)
    hits = engine.search(text=query, ref_id=row["reference_img_id"], mode=mode, limit=50,
                         exclude_reference=False)
    elapsed = (time.perf_counter() - start) * 1000
    return [int(hit["id"]) for hit in hits], elapsed


def evaluate(engine, rows, full_ids, predictions_dir=None):
    gallery = set(map(int, engine.ids))
    metrics = {}
    cases = []
    for mode in MODES:
        aps, times = [], []
        predictions = {}
        for row in rows:
            relevant = set(row["gt_img_ids"])
            if not relevant <= gallery:
                raise ValueError(f"查询 {row['id']} 的部分正例不在图库中。")
            ranking, ms = lookup(engine, row, mode)
            if predictions_dir is not None:
                predictions[str(row["id"])] = ranking
            aps.append([average_precision(ranking, relevant, k) for k in RANKS])
            times.append(ms)
            if row["id"] in {0, 13}:
                cases.append({"id": row["id"], "mode": mode, "reference": row["reference_img_id"],
                              "shared_concept": row["shared_concept"], "relative_caption": row["relative_caption"],
                              "relevant": sorted(relevant), "top5": ranking[:5]})
        metrics[mode] = {f"mAP@{k}": round(float(np.mean(np.array(aps)[:, i])), 6)
                         for i, k in enumerate(RANKS)}
        metrics[mode].update(mean_ms=round(float(np.mean(times)), 3), p95_ms=round(float(np.percentile(times, 95)), 3))
        if predictions_dir is not None:
            save(predictions, predictions_dir / f"{mode}.json")
    rankers = Counter(ranker_for_text(engine.clip_ranker, query_text(row)) for row in rows)
    ranker = next(iter(rankers)) if len(rankers) == 1 else "mixed"
    method = {"feedback-v1": "calibrated_visual_feedback", "contrastive-v2": "contrastive_visual_feedback",
              TRAINED_RANKER: "supervised_composition"}
    report = {"dataset": "CIRCO val", "queries": len(rows), "candidates": len(engine.ids),
              "full_gallery": gallery == full_ids, "model": MODEL, "revision": REVISION,
              "candidate_reference_included": True, "clip_ranker": ranker,
              "combined_method": method.get(ranker, "mixed"), "combined_ranker_counts": dict(rankers),
              "metrics": metrics, "cases": cases}
    if TRAINED_RANKER in rankers:
        report["trained_fusion"] = {"score_weight": engine.fusion.blend, "training": engine.fusion.training}
    if ranker != TRAINED_RANKER or engine.fusion.blend < 1:
        report.update(visual_weight=VISUAL_WEIGHT, feedback_images=FEEDBACK_IMAGES)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("model", help="download and verify pinned model weights")
    build = commands.add_parser("index", help="encode a COCO gallery and export a Web-compatible manifest")
    build.add_argument("--pool", type=Path, help="optional JSON array of COCO IDs for a reduced gallery")
    build.add_argument("--batch-size", type=int, default=16)
    custom = commands.add_parser("index-gallery", help="encode an existing Tutu gallery")
    custom.add_argument("--catalog", required=True, type=Path)
    custom.add_argument("--image-dir", required=True, type=Path)
    custom.add_argument("--output", required=True, type=Path)
    custom.add_argument("--batch-size", type=int, default=16)
    check = commands.add_parser("evaluate", help="compare the three baselines on validation")
    check.add_argument("--predictions-dir", type=Path, help="also export top-50 validation rankings for each mode")
    submit = commands.add_parser("submit", help="write test JSON locally for the official server")
    submit.add_argument("--mode", choices=MODES, default="combined")
    for p in (build, check, submit):
        p.add_argument("--data", required=True, type=Path, help="official CIRCO directory layout")
        p.add_argument("--index-dir", required=True, type=Path, help="directory for catalog.json and clip.npz")
    for p in (check, submit):
        p.add_argument("--output", required=True, type=Path)
        p.add_argument("--clip-ranker", choices=RANKER_OPTIONS, default=os.environ.get("TUTU_CLIP_RANKER"))
        p.add_argument("--composition-model", type=Path, help="trained fusion NPZ for English combined queries")
    args = parser.parse_args()
    if args.command == "model":
        print(download_model())
        return
    if args.command == "index-gallery":
        rows = load(args.catalog)
        build_index(rows["items"] if isinstance(rows, dict) else rows, args.image_dir, args.output, args.batch_size)
        return
    images = args.data / "COCO2017_unlabeled/unlabeled2017"
    catalog, index = args.index_dir / "catalog.json", args.index_dir / "clip.npz"
    if args.command == "index":
        rows = coco_items(args.data, args.pool)
        build_index(rows, images, index, args.batch_size)
        save(rows, catalog)
        print(catalog)
        return
    engine = RetrievalEngine(load(catalog), images, index, clip_ranker=args.clip_ranker,
                             composition_model=args.composition_model)
    info = load(args.data / "COCO2017_unlabeled/annotations/image_info_unlabeled2017.json")
    full_ids = {row["id"] for row in info["images"]}
    if args.command == "evaluate":
        rows = load(args.data / "annotations/val.json")
        if len({row["id"] for row in rows}) != len(rows) or not rows:
            raise ValueError("验证查询必须非空且 ID 唯一。")
        results = evaluate(engine, rows, full_ids, args.predictions_dir)
        save(results, args.output)
        print(json.dumps(results["metrics"], indent=2))
    else:
        rows = load(args.data / "annotations/test.json")
        if len(rows) != 800 or {row["id"] for row in rows} != set(range(800)):
            raise ValueError("正式测试提交必须包含官方 800 条查询。")
        if len(full_ids) != 123403 or set(map(int, engine.ids)) != full_ids:
            raise ValueError("正式测试提交需要完整的 COCO 2017 unlabeled 图库索引。")
        predictions = {str(row["id"]): lookup(engine, row, args.mode)[0] for row in rows}
        save(predictions, args.output)
        print(args.output)


if __name__ == "__main__":
    main()
