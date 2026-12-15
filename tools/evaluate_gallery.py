"""Compare the offline gallery ranker against frozen, binary relevance judgments."""
import argparse
import hashlib
import importlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from io import BytesIO
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/gallery_judgments.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_upload(path):
    with Image.open(path) as source:
        image = source.convert("RGB")
    margin_x = int(image.width * 0.03)
    margin_y = int(image.height * 0.03)
    image = image.crop((margin_x, margin_y, image.width - margin_x, image.height - margin_y))
    image.thumbnail((320, 320), Image.Resampling.LANCZOS)
    out = BytesIO()
    image.save(out, format="JPEG", quality=78)
    return out.getvalue()


def rank_queries(engine, catalog, queries, image_dir):
    """Exercise text, selected-image and uploaded-image search through the same engine API."""
    files = {row["id"]: image_dir / row["file"] for row in catalog}
    rankings = {}
    for query in queries:
        mode = query["mode"]
        reference = query.get("reference")
        if not query["relevant"] or not set(query["relevant"]).issubset(files):
            raise ValueError(f"Missing or unknown relevant images for {query['id']}")
        if mode == "combined" and reference in query["relevant"]:
            raise ValueError(f"Selected gallery reference cannot be relevant for {query['id']}")
        options = {"mode": mode.removeprefix("upload_"), "text": query["text"], "limit": 5}
        if mode.startswith("upload_"):
            options["upload"] = make_upload(files[reference])
        else:
            options["ref_id"] = reference
        hits = engine.search(**options)
        rankings[query["id"]] = [hit["id"] for hit in hits]
    if len(rankings) != len(queries):
        raise ValueError("Duplicate query IDs in the gallery judgments")
    return rankings


def rank(checkout, catalog, queries, clip_index=None, require_chinese=False, clip_ranker=None, composition_model=None):
    # Import just the selected implementation and use the same current fixtures for both.
    sys.path.insert(0, str(checkout.resolve()))
    retrieval = importlib.import_module("tutu.retrieval")
    if Path(retrieval.__file__).resolve() != (checkout / "tutu/retrieval.py").resolve():
        raise ValueError(f"Expected a Tutu checkout at {checkout}")
    image_dir = ROOT / "gallery"
    options = {"clip_ranker": clip_ranker} if clip_ranker else {}
    if composition_model:
        options["composition_model"] = composition_model
    engine = retrieval.RetrievalEngine(catalog, image_dir, clip_index=clip_index, **options)
    rankings = rank_queries(engine, catalog, queries, image_dir)
    encoder = None
    modules = ["retrieval.py", "demo_search.py", "ranking.py"]
    if clip_index:
        clip = importlib.import_module("tutu.clip")
        modules = ["retrieval.py", "clip.py", "clip_ranking.py", "ranking.py"]
        encoder = {"vision_model": clip.MODEL, "vision_revision": clip.REVISION,
                   "weight_sha256": {k: digest(clip.model_dir() / k) for k in clip.FILES}}
        if composition_model:
            modules.append("trained_fusion.py")
            encoder["composition_model_sha256"] = digest(composition_model)
        if getattr(engine.clip, "chinese_encoder", None) is not None:
            zh = importlib.import_module("tutu.multilingual")
            modules.append("multilingual.py")
            encoder.update(text_model=zh.MODEL, text_revision=zh.REVISION,
                           text_weight_sha256={k: digest(zh.directory() / k) for k in zh.FILES})
        else:
            encoder.update(text_model=clip.MODEL, text_revision=clip.REVISION)
            if require_chinese:
                raise ValueError("Chinese queries did not use multilingual weights; install them and rerun.")
    sources = {name: digest(checkout / "tutu" / name) for name in modules
               if (checkout / "tutu" / name).is_file()}
    result = {"backend": engine.backend, "encoder": encoder, "source_sha256": sources, "top5": rankings}
    if clip_index and hasattr(engine, "clip_ranker"):
        result["clip_ranker"] = engine.clip_ranker
    return result


def read_rankings(checkout, clip_index, require_chinese=False, judgments=FIXTURE, language="zh", clip_ranker=None,
                  composition_model=None):
    # Separate interpreters prevent module caching across checkouts.
    args = [sys.executable, __file__, "--rank-root", str(checkout),
            "--judgments", str(judgments), "--language", language]
    if clip_index:
        args.extend(["--clip-index", str(clip_index)])
    if clip_ranker:
        args.extend(["--clip-ranker", clip_ranker])
    if composition_model:
        args.extend(["--composition-model", str(composition_model)])
    if require_chinese:
        args.append("--require-chinese-encoder")
    return json.loads(subprocess.check_output(args, text=True))


def query_metrics(top5, relevant):
    if len(top5) != len(set(top5)) or len(top5) > 5:
        raise ValueError("Each ranking must contain up to five distinct gallery IDs")
    positions = [rank for rank, item in enumerate(top5, 1) if item in relevant]
    dcg = sum(1 / math.log2(1 + r) for r in positions)
    best = sum(1 / math.log2(1 + r) for r in range(1, min(5, len(relevant)) + 1))
    return {"hit@1": int(1 in positions), "mrr@5": 1 / positions[0] if positions else 0.0,
            "ndcg@5": dcg / best}


def summarize(queries, rankings):
    groups = defaultdict(list)
    per_query = {}
    for query in queries:
        metric = query_metrics(rankings[query["id"]], query["relevant"])
        per_query[query["id"]] = metric
        groups["all"].append(metric)
        groups[query["mode"]].append(metric)
        if query["mode"] != "upload_image":
            groups["semantic_queries"].append(metric)
    result = {}
    for name, rows in groups.items():
        result[name] = {"n": len(rows), "hits_at_1": sum(row["hit@1"] for row in rows)}
        for key in rows[0]:
            result[name][key] = round(sum(row[key] for row in rows) / len(rows), 6)
    return result, per_query


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judgments", type=Path, default=FIXTURE, help="Frozen gallery queries and relevance judgments")
    parser.add_argument("--language", choices=("zh", "en"), default="zh", help="Query language in the judgments")
    parser.add_argument("--engine-root", type=Path, default=ROOT, help="Checkout to evaluate; defaults to this repo")
    parser.add_argument("--baseline-root", type=Path, help="Optional old checkout; recompute its baseline top 5")
    parser.add_argument("--baseline-report", type=Path, help="Compare against the current rankings from a saved report")
    parser.add_argument("--output", type=Path, help="Write full report with baseline and current top-5 image IDs")
    parser.add_argument("--clip-index", type=Path, help="Use this same CLIP gallery index for both checkouts")
    parser.add_argument("--clip-ranker", help="CLIP ranking method for the current implementation")
    parser.add_argument("--composition-model", type=Path, help="Supervised fusion weights for the current implementation")
    parser.add_argument("--require-chinese-encoder", action="store_true",
                        help="Fail if current CLIP engine did not use multilingual weights on Chinese queries")
    parser.add_argument("--rank-root", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.require_chinese_encoder or args.clip_ranker or args.composition_model) and not args.clip_index:
        parser.error("Model and ranker options require --clip-index")
    gallery = ROOT / "gallery"
    catalog_path = gallery / "catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    fixture = json.loads(args.judgments.read_text(encoding="utf-8"))
    queries = fixture["queries"]
    if args.language == "en":
        if args.require_chinese_encoder or any("text_en" not in q for q in queries):
            parser.error("English evaluation requires text_en for every query and no --require-chinese-encoder")
        queries = [dict(q, text=q["text_en"]) for q in queries]
    if args.rank_root is not None:
        print(json.dumps(rank(args.rank_root, catalog, queries, args.clip_index,
                              args.require_chinese_encoder, args.clip_ranker, args.composition_model)))
        return
    image_digests = {row["id"]: digest(gallery / row["file"]) for row in catalog}
    photos_digest = hashlib.sha256(json.dumps(image_digests, sort_keys=True).encode()).hexdigest()
    signatures = dict(judgments=digest(args.judgments), catalog=digest(catalog_path), photos=photos_digest)
    if args.language != "zh":
        signatures["language"] = args.language
    if args.clip_index:
        signatures["clip_index"] = digest(args.clip_index)
    if args.baseline_root is not None:
        before = read_rankings(args.baseline_root, args.clip_index, judgments=args.judgments, language=args.language)
    elif args.baseline_report is not None:
        previous = json.loads(args.baseline_report.read_text(encoding="utf-8"))
        if ("clip_index" in previous["inputs_sha256"]) != bool(args.clip_index):
            parser.error("The saved baseline uses a different backend. Specify a matching --baseline-report or --baseline-root.")
        if previous["inputs_sha256"] != signatures:
            parser.error("Judgments or gallery differ from the saved baseline; pass --baseline-root to rerun it.")
        before = previous["current"]
    else:
        before = None
    after = read_rankings(args.engine_root, args.clip_index, args.require_chinese_encoder,
                          args.judgments, args.language, args.clip_ranker, args.composition_model)
    after["metrics"], new_queries = summarize(queries, after["top5"])
    result = {
        "benchmark": fixture.get("benchmark", "Tutu 内置图库"),
        "scope": fixture.get("definition", ""),
        "gallery_size": len(catalog),
        "inputs_sha256": signatures,
        "current": after,
    }
    if before is not None:
        before["metrics"], old_queries = summarize(queries, before["top5"])
        changes = {"new_hit": [], "lost_hit": [], "still_missed": [], "kept_hit": []}
        diagnostic_cases = []
        for query in queries:
            key = query["id"]
            old = old_queries[key]
            new = new_queries[key]
            if old["hit@1"] == new["hit@1"]:
                bucket = "kept_hit" if new["hit@1"] else "still_missed"
            else:
                bucket = "new_hit" if new["hit@1"] else "lost_hit"
            changes[bucket].append(key)
            if bucket != "kept_hit":
                detail = {"id": key, "mode": query["mode"], "text": query["text"],
                          "reference": query.get("reference"), "change": bucket, "relevant": query["relevant"]}
                for name, ranking in (("baseline", before["top5"][key]), ("current", after["top5"][key])):
                    first = next((rank for rank, item in enumerate(ranking, 1) if item in query["relevant"]), None)
                    detail[name] = {"top1": next(iter(ranking), None), "first_relevant_at_5": first}
                diagnostic_cases.append(detail)
        result.update(baseline=before, hit_at_1_changes=changes, diagnostic_cases=diagnostic_cases)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {"current": after["metrics"]}
    if before is not None:
        summary.update(baseline=before["metrics"], hit_at_1_changes=changes)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
