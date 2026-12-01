"""Evaluate the frozen FashionIQ validation queries on available official per-category candidate images."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.prepare_fashioniq_training import CATEGORIES, atomic, digest, image_content, metadata
from tools.train_composition import SEED, Split, evaluate, load_split, metrics
from tools.index_circo_full import BLOCK, block, open_encoder
from tutu.clip import ClipEncoder, MODEL, REVISION
from tutu.trained_fusion import TrainedFusion, sha256_file


def prepare(root, workers, encoders):
    folder = root / "images"
    meta = root / "metadata"
    _, urls, hashes, ambiguous = metadata(meta)
    official = {c: set(json.loads((meta / f"split.{c}.val.json").read_text())) for c in CATEGORIES}
    all_ids = set.union(*official.values())
    urls_ok = {k for k in all_ids if k in urls and "/images/I/" in urls[k]}
    eligible = urls_ok - ambiguous
    val = load_split(root / "val.npz")
    train = load_split(root / "train.npz")
    frozen_ids = set(val.image_ids)
    if not frozen_ids <= eligible or frozen_ids.intersection(train.image_ids):
        raise ValueError("Frozen validation items must belong to the eligible image-disjoint split")

    def read_source(k):
        return image_content(k, urls[k], folder)

    with ThreadPoolExecutor(workers) as pool:
        photos = {}
        for i, (key, signature) in enumerate(pool.map(read_source, sorted(eligible)), 1):
            if signature:
                photos[key] = signature
            if i % 2000 == 0:
                print(f"Checked {i}/{len(eligible)} validation images", flush=True)
        train_pixels = {s for _, s in pool.map(read_source, train.image_ids)}
    if None in train_pixels:
        raise ValueError("Missing a training image required for the leakage check")

    excluded_train_pixels = {k for k in photos if photos[k] in train_pixels}
    # Keep the exact frozen reference and target ASINs whenever aliases share their pixels.
    distinct = set()
    seen_pixels = set()
    for key in sorted(photos, key=lambda k: (k not in frozen_ids, k)):
        if key not in excluded_train_pixels and photos[key] not in seen_pixels:
            distinct.add(key)
            seen_pixels.add(photos[key])
    if not frozen_ids <= distinct:
        raise ValueError("A frozen reference or target could not be preserved")
    excluded_val_pixels = set(photos) - distinct - excluded_train_pixels
    per_category = {}
    for c, ids in official.items():
        qmask = val.categories == c
        subset = set(val.image_ids[val.targets[qmask]]) | set(val.image_ids[val.references[qmask]])
        if not subset <= ids & distinct:
            raise ValueError(f"Frozen category items missing from {c}")
        per_category[c] = {
            "official_val_ids": len(ids), "missing_product_url_or_generic_artwork": len(ids - urls_ok),
            "cross_official_train_val_id_excluded": len(ids & urls_ok & ambiguous),
            "attempted_image_urls": len(ids & eligible), "unavailable_or_too_small": len((ids & eligible) - photos.keys()),
            "same_as_training_pixels_excluded": len(ids & excluded_train_pixels),
            "additional_duplicate_val_pixels_excluded": len(ids & excluded_val_pixels),
            "candidates": len(ids & distinct), "coverage_of_official": len(ids & distinct) / len(ids),
            "original_frozen_subset_candidates": len(subset), "frozen_subset_images_retained": len(subset),
        }
    keys = sorted(distinct)
    positions = {k: i for i, k in enumerate(keys)}
    images = np.empty((len(keys), 512), dtype=np.float32)
    for i, key in enumerate(val.image_ids):
        images[positions[key]] = val.images[i]
    extras = sorted(distinct - frozen_ids)
    image_digest = digest("\n".join(k + " " + photos[k] for k in keys).encode())
    shard_dir = root / ("expanded-blocks-" + REVISION[:8] + "-" + image_digest[:16])
    shard_dir.mkdir(exist_ok=True)
    jobs = []
    for start in range(0, len(extras), BLOCK):
        subset = extras[start:start+BLOCK]
        jobs.append((shard_dir / f"{start:05d}.npy", subset))
    with ProcessPoolExecutor(encoders, initializer=open_encoder) as processes:
        tasks = [processes.submit(block, out, [k + ".jpg" for k in subset], folder, False)
                 for out, subset in jobs]
        count = 0
        for job in as_completed(tasks):
            count += job.result()
            print(f"Encoded {count}/{len(extras)} additional images", flush=True)
    for out, subset in jobs:
        images[[positions[k] for k in subset]] = np.load(out, allow_pickle=False)
    mask = np.array([[key in official[c] for c in CATEGORIES] for key in keys], dtype=bool)
    source_report = {
        "official_annotation_sha256": hashes, "source": "https://github.com/XiaoxiaoGuo/fashion-iq",
        "candidate_scope": "All eligible reachable official validation product URLs, restricted to the query category; excludes overlapping splits, duplicate decoded pixels and failed URLs.",
        "per_category": per_category, "union_candidates": len(keys), "frozen_val_pixels_reused": len(frozen_ids),
        "additional_images_encoded": len(extras), "train_npz_sha256": sha256_file(root / "train.npz"),
        "val_npz_sha256": sha256_file(root / "val.npz"),
        "selected_id_and_decoded_pixel_hash_sha256": image_digest,
        "image_vector_sha256": hashlib.sha256(images.tobytes()).hexdigest(),
        "model": MODEL, "revision": REVISION, "image_batch_size": 16,
    }
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
        out = Path(tmp.name)
        try:
            np.savez(tmp, ids=keys, images=images, mask=mask, category_order=CATEGORIES,
                     coverage=json.dumps(source_report, sort_keys=True))
            tmp.close()
            out.replace(root / "expanded-val-catalog.npz")
        finally:
            out.unlink(missing_ok=True)
    print(json.dumps(per_category), flush=True)


def export(root, category, output):
    """Export an exact category slice as a local Tutu catalog and CLIP index."""
    with np.load(root / "expanded-val-catalog.npz", allow_pickle=False) as source:
        cat_idx = source["category_order"].tolist().index(category)
        included = source["mask"][:, cat_idx]
        ids, vectors = source["ids"][included], source["images"][included]
        provenance = json.loads(str(source["coverage"]))
    if (provenance["model"], provenance["revision"]) != (MODEL, REVISION):
        raise ValueError("Catalog features do not match the current CLIP encoder")
    urls = {}
    for cat in CATEGORIES:
        name = f"asin2url.{cat}.txt"
        content = (root / "metadata" / name).read_bytes()
        if digest(content) != provenance["official_annotation_sha256"][name]:
            raise ValueError(f"Image URL table has changed: {name}")
        urls.update(line.split() for line in content.decode().splitlines())
    label = {"dress": "连衣裙", "shirt": "衬衫", "toptee": "上衣"}[category]
    items = []
    for key in ids.tolist():
        filename = f"{key}.jpg"
        with Image.open(root / "images" / filename) as image:
            width, height = image.size
        items.append({"id": key, "title": f"{label} · {key}", "category": label, "file": filename,
                      "source_url": urls[key].replace("http://", "https://", 1), "width": width, "height": height})
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            np.savez(stream, ids=ids, vectors=vectors, model=MODEL, revision=REVISION)
            stream.close()
            tmp.replace(output / "clip.npz")
        finally:
            tmp.unlink(missing_ok=True)
    atomic(output / "catalog.json", (json.dumps(items, ensure_ascii=False, indent=2) + "\n").encode())
    print(f"{category}: {len(items)} images; catalog and index in {output}. Image root: {root / 'images'}")


def summarize(baseline, trained):
    old = np.asarray(baseline)
    new = np.asarray(trained)
    change = (new <= 10).astype(int) - (old <= 10).astype(int)
    samples = np.random.default_rng(SEED).choice(change, (5000, len(change))).mean(axis=1)
    def statistics(ranks):
        return {**metrics(ranks), "R@50": float(np.mean(ranks <= 50))}
    return {"queries": len(change), "contrastive-v2": statistics(old), "trained": statistics(new),
            "new_hits_at_10": int((change > 0).sum()), "lost_hits_at_10": int((change < 0).sum()),
            "paired_R@10_difference": float(change.mean()),
            "paired_R@10_95pct_query_bootstrap": np.quantile(samples, [.025, .975]).tolist()}


def score(root, model_path, report_path):
    val = load_split(root / "val.npz")
    model = TrainedFusion.load(model_path)
    neutral = ClipEncoder().text("a photo")
    with np.load(root / "expanded-val-catalog.npz", allow_pickle=False) as features:
        ids, images, mask = (features[x] for x in ("ids", "images", "mask"))
        order = features["category_order"].tolist()
        source = json.loads(str(features["coverage"]))
    if source["val_npz_sha256"] != sha256_file(root / "val.npz"):
        raise ValueError("The validation feature archive changed after catalog encoding")
    ranks = defaultdict(list)
    classes = {}
    per_query = []
    for i, cat in enumerate(order):
        qmask = val.categories == cat
        pool = mask[:, i]
        cat_ids = ids[pool]
        positions = {key: j for j, key in enumerate(cat_ids)}
        refs = np.array([positions[k] for k in val.image_ids[val.references[qmask]]])
        targets = np.array([positions[k] for k in val.image_ids[val.targets[qmask]]])
        subset = Split(cat_ids, images[pool], refs, targets, val.text[qmask], val.prompted[qmask])
        results = evaluate(subset, neutral, model.residual, (0, model.blend))
        classes[cat] = summarize(results[0], results[model.blend])
        for row, before, after in zip(np.flatnonzero(qmask), results[0], results[model.blend]):
            per_query.append({"frozen_val_row": int(row), "category": cat,
                              "reference_id": str(val.image_ids[val.references[row]]),
                              "target_id": str(val.image_ids[val.targets[row]]),
                              "contrastive_v2_rank": int(before), "trained_rank": int(after)})
        for method, rows in results.items():
            ranks[method].extend(rows)
    final = {"diagnostic": f"FashionIQ sampled {len(val.targets)} validation queries; available official class-specific galleries",
             "query_scope": "Frozen validation triplets, exactly one labeled target, reference excluded; paired comparisons share CLIP vectors and gallery order.",
             "trained_model_sha256": sha256_file(model_path), "sources": source, "categories": classes,
             "overall": summarize(ranks[0], ranks[model.blend]), "per_query": per_query}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    atomic(report_path, (json.dumps(final, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())
    print(json.dumps(final["overall"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "evaluate", "export"))
    parser.add_argument("--data", type=Path, default=Path.home() / ".cache/tutu/training-round3/fashioniq")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--encoders", type=int, default=3)
    parser.add_argument("--model", type=Path, default=Path("models/composition-round3.npz"))
    parser.add_argument("--report", type=Path, default=Path("docs/experiments/round3/fashioniq-catalog.json"))
    parser.add_argument("--category", choices=CATEGORIES, help="category for the export command")
    parser.add_argument("--output-dir", type=Path, help="export destination (default: DATA/web-CATEGORY)")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.data.expanduser(), args.workers, args.encoders)
    elif args.command == "evaluate":
        score(args.data.expanduser(), args.model, args.report)
    else:
        if args.category is None:
            parser.error("export requires --category")
        root = args.data.expanduser()
        export(root, args.category, args.output_dir.expanduser() if args.output_dir else root / f"web-{args.category}")
