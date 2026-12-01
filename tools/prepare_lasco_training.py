"""Prepare a reproducible LaSCo training sample using the original annotations and COCO photographs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import tempfile
import time
import urllib.request
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tutu.circo import save
from tutu.clip import ClipEncoder, MODEL, REVISION

LASCO_REVISION = "311f4d7d4bc069fc2d8abd3bf523cdfae6b5800f"
ANNOTATIONS = f"https://raw.githubusercontent.com/levymsn/LaSCo/{LASCO_REVISION}/downloads"
COCO = "https://s3.amazonaws.com/images.cocodataset.org"
PREFIX = "tutu-round3-lasco:"
FINGERPRINTS = Path(__file__).resolve().parents[1] / "docs/experiments/round3/circo2017-jpeg-sha256.bin"
FINGERPRINTS_HASH = "49ff1012a0ce19e23303dd2df170c19e9bcc6613de2d9963d91fe79ed4811a84"
CHECKSUMS = {
    "train": "77ab90f10b7658ba1002661e99a816756f4785f96416a1716bafe86386e25a9c",
    "val": "7d25c8bd296ac463da3754f2737b2a713a94657c0efb50599a9191732ff3bf86",
}
CIRCO_IDS_HASH = "fa6b6e038b1c5629350010e3f8efe6d198745ac21b81581648c6df386bc484db"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        name = Path(stream.name)
    try:
        name.write_bytes(data)
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def download(url, jpeg=False):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                blob = response.read()
                if len(blob) != int(response.headers.get("Content-Length", len(blob))):
                    raise ValueError(f"Partial file: {url}")
                if jpeg:
                    etag = response.headers.get("ETag", "").strip('"')
                    if re.fullmatch("[a-fA-F0-9]{32}", etag) and hashlib.md5(blob).hexdigest() != etag.lower():
                        raise ValueError(f"COCO ETag mismatch: {url}")
            if jpeg:
                with Image.open(BytesIO(blob)) as img:
                    if img.format != "JPEG":
                        raise ValueError(f"Expected JPEG: {url}")
                    img.verify()
            return blob
        except (HTTPException, OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def source_rows(data, split):
    path = data / "annotations" / f"{split}.json"
    if not path.exists():
        write_atomic(path, download(f"{ANNOTATIONS}/lasco_{split}.json"))
    blob = path.read_bytes()
    digest = sha256(blob)
    if digest != CHECKSUMS[split]:
        raise ValueError(f"Annotation checksum mismatch: {path}")
    return json.loads(blob), digest


def sample(rows, size, blocked, split):
    eligible, rejected, seen = [], 0, set()
    non_english = 0
    for row in rows:
        ref, target = row["query-image"][0], row["target-image"][0]
        if ref in blocked or target in blocked:
            rejected += 1
            continue
        if not re.search(r"[A-Za-z]", row["query-text"]):
            non_english += 1
            continue
        if ref == target:
            continue
        triplet = (ref, target, row["query-text"].strip())
        if triplet in seen:
            continue
        seen.add(triplet)
        eligible.append(row)
    if len(eligible) < size:
        raise ValueError(f"{split}: only {len(eligible)} eligible rows for {size} requested")
    eligible.sort(key=lambda row: sha256((PREFIX + str(row["qid"])).encode()))
    chosen = eligible[:size]
    if len({r["qid"] for r in chosen}) != size:
        raise ValueError("Duplicate selected query IDs")
    images = {}
    for row in chosen:
        for key in ("query-image", "target-image"):
            image_id, filename = row[key]
            if filename != f"{split}2014/COCO_{split}2014_{image_id:012d}.jpg":
                raise ValueError(f"Unexpected image path: {filename}")
            images[image_id] = filename
    counts = {"official_triplets": len(rows), "excluded_blocked_image_rows": rejected,
              "excluded_queries_without_ascii_letter": non_english, "eligible_unique_triplets": len(eligible), "sampled_triplets": size, "sampled_images": len(images),
              "distinct_reference_ids": len({r["query-image"][0] for r in chosen}),
              "distinct_target_ids": len({r["target-image"][0] for r in chosen}),
              "distinct_texts": len({r["query-text"].strip() for r in chosen})}
    return chosen, images, counts


def ensure_photo(data, filename):
    dest = data / "images" / filename
    if dest.exists():
        try:
            with Image.open(dest) as img:
                img.verify()
            return
        except (OSError, ValueError):
            pass
    write_atomic(dest, download(f"{COCO}/{filename}", jpeg=True))


def fetch_images(data, paths, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, _ in enumerate(pool.map(lambda name: ensure_photo(data, name), paths), 1):
            if n % 500 == 0:
                print(f"COCO images ready: {n}/{len(paths)}", flush=True)


def gallery_hashes(ids, file, archive):
    packed = file.read_bytes()
    if len(packed) != 32 * len(ids) or sha256(packed) != FINGERPRINTS_HASH:
        raise ValueError("Invalid full-gallery JPEG SHA-256 file")
    if archive is not None:
        with ZipFile(archive) as source:
            actual = {int(Path(entry.filename).stem): hashlib.sha256(source.read(entry)).digest()
                      for entry in source.infolist() if entry.filename.endswith(".jpg")}
        if actual.keys() != ids or b"".join(actual[key] for key in sorted(ids)) != packed:
            raise ValueError("Image fingerprint file differs from the official COCO archive")
    hashes = {}
    for pos, key in enumerate(sorted(ids)):
        fingerprint = packed[32 * pos:32 * (pos + 1)]
        hashes.setdefault(fingerprint, []).append(f"circo/{key}")
    return hashes


def clean_sample(data, split, rows, size, blocked_ids, blocked_content, workers):
    excluded = {}
    examined = {}
    while True:
        chosen, images, stats = sample(rows, size, blocked_ids | excluded.keys(), split)
        new_images = {key: name for key, name in images.items() if key not in examined}
        fetch_images(data, list(new_images.values()), workers)
        for key, name in new_images.items():
            examined[key] = hashlib.sha256((data / "images" / name).read_bytes()).digest()
        matched = {key: {"jpeg_sha256": examined[key].hex(), "identical_to": blocked_content[examined[key]]}
                   for key in images if examined[key] in blocked_content}
        if matched:
            excluded.update(matched)
            print(f"{split}: replacing triplets containing {len(matched)} blocked JPEGs", flush=True)
            continue
        stats.update(excluded_byte_identical_image_ids=excluded, final_byte_overlap=0,
                     distinct_sampled_jpeg_contents=len({examined[key] for key in images}))
        return chosen, images, {key: examined[key] for key in images}, stats


def encode_split(data, split, rows, images, encoder):
    ids = sorted(images)
    vectors = []
    pixel_hash = hashlib.sha256()
    for i in range(0, len(ids), 16):
        batch = []
        for key in ids[i:i + 16]:
            blob = (data / "images" / images[key]).read_bytes()
            pixel_hash.update(hashlib.sha256(blob).digest())
            with Image.open(BytesIO(blob)) as img:
                batch.append(ImageOps.exif_transpose(img).convert("RGB"))
        vectors.append(encoder.images(batch))
    texts = [r["query-text"].strip() for r in rows]
    text_cache = {t: encoder.text(t) for t in dict.fromkeys(texts)}
    prompts = {t: encoder.text("a photo of " + t) for t in text_cache}
    features = {
        "model": np.array(MODEL), "revision": np.array(REVISION),
        "qids": np.array([str(r["qid"]) for r in rows]),
        "ref_ids": np.array([str(r["query-image"][0]) for r in rows]),
        "target_ids": np.array([str(r["target-image"][0]) for r in rows]),
        "texts": np.array(texts), "image_ids": np.array(list(map(str, ids))),
        "image_vectors": np.concatenate(vectors), "text_vectors": np.stack([text_cache[t] for t in texts]),
        "prompt_vectors": np.stack([prompts[t] for t in texts]), "neutral_vector": encoder.text("a photo"),
    }
    digests = {}
    for key, array in features.items():
        if key.endswith(("_vectors", "_vector")):
            if array.dtype != np.float32 or array.shape[-1] != 512 or not np.allclose(np.linalg.norm(array, axis=-1), 1, atol=1e-5):
                raise ValueError(f"Invalid {key}")
        digests[key] = sha256(array.tobytes())
    out = data / f"{split}.npz"
    with tempfile.NamedTemporaryFile(dir=data, delete=False) as stream:
        path = Path(stream.name)
    try:
        with path.open("wb") as stream:
            np.savez(stream, **features)
        path.replace(out)
    finally:
        path.unlink(missing_ok=True)
    return {"sampled_jpeg_sha256_chain_in_numeric_id_order": pixel_hash.hexdigest(), "array_sha256": digests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home() / ".cache/tutu/training-round3/lasco")
    parser.add_argument("--circo-metadata", type=Path,
                        default=Path.home() / ".cache/tutu/circo-full/COCO2017_unlabeled/annotations/image_info_unlabeled2017.json")
    parser.add_argument("--circo-fingerprints", type=Path, default=FINGERPRINTS,
                        help="32-byte photo SHA-256 records in numeric COCO ID order")
    parser.add_argument("--verify-circo-archive", type=Path,
                        help="independently recompute all image hashes from the official unlabeled2017.zip")
    parser.add_argument("--train-size", type=int, default=8000)
    parser.add_argument("--val-size", type=int, default=400)
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if min(args.train_size, args.val_size, args.workers) < 1:
        parser.error("sizes and workers must be positive")
    circo = {row["id"] for row in json.loads(args.circo_metadata.read_bytes())["images"]}
    circo_ids_hash = sha256(",".join(map(str, sorted(circo))).encode())
    if len(circo) != 123403 or circo_ids_hash != CIRCO_IDS_HASH:
        raise ValueError("Expected all 123403 CIRCO gallery IDs")
    hashes = gallery_hashes(circo, args.circo_fingerprints, args.verify_circo_archive)
    summary = {"dataset": "LaSCo", "authors_repository": "https://github.com/levymsn/LaSCo",
               "annotation_revision": LASCO_REVISION, "official_image_source": COCO,
               "official_references": ["https://github.com/levymsn/LaSCo", "https://cocodataset.org/#download"],
               "label_origin": "VQA2.0 annotations reformulated as composed retrieval queries",
               "sampling": "deduplicate (ref,target,trimmed text), drop self, excluded image, or text without an ASCII letter; take lowest SHA256 of prefix+qid",
               "sampling_prefix": PREFIX, "exclusion_gallery_ids": len(circo),
               "exclusion_gallery_ids_sha256": circo_ids_hash, "exclusion_jpeg_hash_table_sha256": FINGERPRINTS_HASH,
               "exclusion_jpeg_hash_table_encoding": "32 bytes per JPEG, numeric COCO ID order",
               "exact_content_filter": "Exclude reference/target byte-identical to CIRCO or a previous split; refill deterministically from same ranked official split",
               "clip_model": MODEL, "clip_revision": REVISION, "image_batch_size": 16, "text_batch_size": 1,
               "splits": {}}
    subsets = {}
    blocked = set(circo)
    for split, size in (("train", args.train_size), ("val", args.val_size)):
        rows, digest = source_rows(args.data, split)
        chosen, images, checked, stats = clean_sample(args.data, split, rows, size, blocked, hashes, args.workers)
        subsets[split] = (chosen, images)
        if set(images) & blocked:
            raise ValueError(f"{split}: exclusion overlap")
        blocked.update(images)
        for key, digest_bytes in checked.items():
            hashes.setdefault(digest_bytes, []).append(f"{split}/{key}")
        summary["splits"][split] = dict(stats, official_annotation_sha256=digest, overlap_circo_image_ids=0)
        print(split, stats, flush=True)
    summary["train_val_overlap_image_ids"] = len(subsets["train"][1].keys() & subsets["val"][1].keys())
    encoder = ClipEncoder()
    for split, (chosen, images) in subsets.items():
        summary["splits"][split].update(encode_split(args.data, split, chosen, images, encoder))
        print(f"Saved {args.data / (split + '.npz')}", flush=True)
    save(summary, args.report)


if __name__ == "__main__":
    main()
