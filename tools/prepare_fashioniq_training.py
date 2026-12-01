"""Prepare fixed balanced FashionIQ train/val samples using the authors' annotations and image URL list."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import urlopen
import zipfile
import zlib

import numpy as np
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tutu.clip import ClipEncoder, MODEL, REVISION, download_model

ANNOTATIONS = "https://github.com/XiaoxiaoGuo/fashion-iq"
METADATA = "https://github.com/hongwang600/fashion-iq-metadata"
ANN_REV = "f71b16c3b09ef03b02c0fed160fa072fb3b8aa16"
META_REV = "3bb39d7d9a024d92f1b0fd0929b38d73dff24a0a"
CATEGORIES = ("dress", "shirt", "toptee")
SPLITS = ("train", "val")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=35) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
        except (URLError, TimeoutError, OSError):
            if attempt == 3:
                raise
        time.sleep(2 ** attempt)


def atomic(path, raw):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(raw)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def metadata(cache):
    files = {}
    captions = {}
    urls = {}
    split_ids = {s: set() for s in SPLITS}
    def obtain(repo, rev, rel):
        path = cache / rel.split("/")[-1]
        if not path.exists():
            raw_url = repo.replace("github.com/", "raw.githubusercontent.com/") + f"/{rev}/{rel}"
            atomic(path, fetch(raw_url))
        raw = path.read_bytes()
        files[path.name] = digest(raw)
        return raw.decode("utf-8")
    for cat in CATEGORIES:
        for line in obtain(METADATA, META_REV, f"image_url/asin2url.{cat}.txt").splitlines():
            image_id, url = line.split()
            urls[image_id] = url
        for split in SPLITS:
            rows = json.loads(obtain(ANNOTATIONS, ANN_REV, f"captions/cap.{cat}.{split}.json"))
            ids = set(json.loads(obtain(ANNOTATIONS, ANN_REV, f"image_splits/split.{cat}.{split}.json")))
            if any(r["candidate"] not in ids or r["target"] not in ids for r in rows):
                raise ValueError(f"Triplet outside official split {cat}/{split}")
            captions[cat, split] = rows
            split_ids[split].update(ids)
    return captions, urls, files, split_ids["train"] & split_ids["val"]


def candidate_rows(captions, urls, ambiguous_ids, split, cat, n):
    # Deterministic oversampling leaves spares for removed images or duplicate pixels.
    def key(i):
        return digest(f"tutu-fashioniq-v1/{split}/{cat}/{i}".encode())
    rows = captions[cat, split]
    result = []
    for i in sorted(range(len(rows)), key=key):
        row = rows[i]
        ref, target = row["candidate"], row["target"]
        if (ref == target or ref not in urls or target not in urls
                or any("/images/I/" not in urls[k] for k in (ref, target))
                or ref in ambiguous_ids or target in ambiguous_ids):
            continue
        result.append((i, ref, target, " and ".join(c.strip() for c in row["captions"])))
        if len(result) == n + max(n // 5, 30):
            break
    return result


def image_content(image_id, url, folder):
    path = folder / f"{image_id}.jpg"
    # FashionIQ uses Amazon's legacy origin; the same paths are on its current HTTPS image CDN.
    parts = urlsplit(url)
    if parts.hostname not in {"ecx.images-amazon.com", "images-na.ssl-images-amazon.com", "images.amazon.com",
                              "m.media-amazon.com"} or not parts.path.startswith("/images/"):
        raise ValueError(f"Unexpected image URL for {image_id}: {url}")
    for cached in (True, False):
        if cached and not path.exists():
            continue
        try:
            raw = path.read_bytes() if cached else fetch("https://m.media-amazon.com" + parts.path)
        except HTTPError as exc:
            if exc.code in (403, 404, 410):
                return image_id, None
            raise
        try:
            with Image.open(BytesIO(raw)) as image:
                pixels = image.convert("RGB")
                if min(pixels.size) < 48:
                    return image_id, None
                signature = digest(str(pixels.size).encode("ascii") + pixels.tobytes())
        except (UnidentifiedImageError, OSError):
            if cached:
                continue
            return image_id, None
        if not cached:
            atomic(path, raw)
        return image_id, signature
    raise ValueError(f"Could not read {image_id}")


def encode(path, chosen, categories, images, encoder):
    keys = sorted({img for _, ref, target, _ in chosen for img in (ref, target)})
    visual = np.empty((len(keys), 512), dtype=np.float32)
    for start in range(0, len(keys), 16):
        batch = []
        for key in keys[start:start+16]:
            with Image.open(images / f"{key}.jpg") as image:
                batch.append(image.convert("RGB"))
        visual[start:start+len(batch)] = encoder.images(batch)
    texts = [x[-1] for x in chosen]
    text_vectors = np.stack([encoder.text(t) for t in texts])
    prompt_vectors = np.stack([encoder.text("a photo of " + t) for t in texts])
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            np.savez(out, image_ids=np.array(keys), image_vectors=visual, texts=np.array(texts),
                     categories=np.array(categories),
                     ref_ids=np.array([x[1] for x in chosen]), target_ids=np.array([x[2] for x in chosen]),
                     text_vectors=text_vectors, prompt_vectors=prompt_vectors, model=MODEL, revision=REVISION)
            out.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return keys


def check_circo_copy(archive, image_dir, ids):
    # Different CRC/size pairs establish different bytes; read only potential matches.
    with zipfile.ZipFile(archive) as source:
        members = {}
        for info in source.infolist():
            if not info.is_dir():
                members.setdefault((info.file_size, info.CRC), []).append(info)
        matches = []
        for key in sorted(ids):
            raw = (image_dir / f"{key}.jpg").read_bytes()
            for entry in members.get((len(raw), zlib.crc32(raw)), []):
                if source.read(entry) == raw:
                    matches.append((key, entry.filename))
        if matches:
            raise ValueError(f"Training/validation contains CIRCO image copies: {matches}")
        return {"archive": archive.name, "archive_files": sum(map(len, members.values())),
                "fashioniq_images_checked": len(ids), "exact_file_copies": 0}


def prepare(args):
    cache = args.data.expanduser()
    meta, images = cache / "metadata", cache / "images"
    meta.mkdir(parents=True, exist_ok=True)
    images.mkdir(exist_ok=True)
    captions, urls, files, ambiguous_ids = metadata(meta)
    counts = {"train": args.train_per_category, "val": args.val_per_category}
    proposals = {(split, cat): candidate_rows(captions, urls, ambiguous_ids, split, cat, counts[split])
                 for split in SPLITS for cat in CATEGORIES}
    needed = sorted({img for rows in proposals.values() for _, ref, tgt, _ in rows for img in (ref, tgt)})
    fingerprints = {}
    with ThreadPoolExecutor(args.workers) as pool:
        for i, (key, signature) in enumerate(pool.map(lambda k: image_content(k, urls[k], images), needed), 1):
            if signature:
                fingerprints[key] = signature
            if i % 500 == 0:
                print(f"Checked {i}/{len(needed)} source images", flush=True)

    # Exclude duplicate pixels under distinct ASINs. Identical vectors must not cross train/val.
    multiplicity = Counter(fingerprints.values())
    usable = {key for key, sig in fingerprints.items() if multiplicity[sig] == 1}
    report = {"dataset": "FashionIQ", "annotation_source": ANNOTATIONS, "annotation_revision": ANN_REV,
              "image_url_source": METADATA, "image_url_revision": META_REV,
              "terms": "The annotation repository names the Community Data License Agreement (variant unspecified). Product image rights remain with their owners; original images are cached locally.",
              "paper": "https://openaccess.thecvf.com/content/CVPR2021/html/Wu_Fashion_IQ_A_New_Dataset_Towards_Retrieving_Images_by_Natural_CVPR_2021_paper.html",
              "sampling": "Within each official category/split, sort zero-based annotation indices by SHA-256('tutu-fashioniq-v1/{split}/{category}/{index}'). Exclude cross-split ASINs, missing files, duplicate pixels, and duplicate or contradictory ref/text labels.",
              "caption": "Two author-provided relative captions joined in published order by ' and '. No category or target name added.",
              "model": MODEL, "revision": REVISION, "image_batch_size": 16, "annotation_file_sha256": files,
              "candidate_asins": len(needed), "readable_images": len(fingerprints), "unique_pixel_images": len(usable),
              "unavailable_or_undersized": len(needed) - len(fingerprints), "unavailable_asins": sorted(set(needed)-set(fingerprints)),
              "duplicate_pixel_asins_excluded": len(fingerprints) - len(usable),
              "eligibility": "Only /images/I/ product image URLs. Exclude /images/G/ generic brand/category graphics. IDs are the original Amazon ASINs.",
              "official_triplet_counts": {cat: {split: len(captions[cat, split]) for split in SPLITS} for cat in CATEGORIES},
              "official_cross_split_asins_excluded": len(ambiguous_ids), "splits": {}}
    download_model()
    encoder = ClipEncoder()
    disjoint = set()
    for split in SPLITS:
        selected = []
        chosen_indices = {}
        seen = set()
        categories = []
        for cat in CATEGORIES:
            valid = []
            # Exclude ambiguous targets even when one duplicate annotation was outside the sampled pool.
            targets = {}
            for row in captions[cat, split]:
                pair = (row["candidate"], " and ".join(c.strip() for c in row["captions"]))
                targets.setdefault(pair, set()).add(row["target"])
            for row in proposals[split, cat]:
                i, ref, tgt, phrase = row
                if ref not in usable or tgt not in usable or (ref, phrase) in seen or len(targets[ref, phrase]) != 1:
                    continue
                valid.append(row)
                seen.add((ref, phrase))
                if len(valid) == counts[split]:
                    break
            if len(valid) != counts[split]:
                raise ValueError(f"Too few eligible triplets in {cat}/{split}: {len(valid)}")
            selected.extend(valid)
            categories.extend([cat] * len(valid))
            chosen_indices[cat] = [x[0] for x in valid]
        print(f"Encoding {split}: {len(selected)} queries", flush=True)
        path = cache / f"{split}.npz"
        keys = encode(path, selected, categories, images, encoder)
        if disjoint.intersection(keys):
            raise ValueError("Train/val image overlap")
        disjoint.update(keys)
        byte_manifest = "\n".join(key + " " + digest((images / f"{key}.jpg").read_bytes()) for key in keys)
        report["splits"][split] = {"queries": len(selected), "images": len(keys), "queries_per_category": counts[split],
                                   "official_row_indices": chosen_indices, "source_image_manifest_sha256": digest(byte_manifest.encode()),
                                   "features_sha256": digest(path.read_bytes())}
        print(path, flush=True)
    report["train_val_image_id_overlap"] = report["train_val_identical_decoded_image_overlap"] = 0
    if args.circo_archive is not None:
        report["circo_overlap_check"] = check_circo_copy(args.circo_archive, images, disjoint)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    atomic(args.report, (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home()/".cache/tutu/training-round3/fashioniq")
    parser.add_argument("--report", type=Path, default=Path("docs/experiments/round3/fashioniq-data.json"))
    parser.add_argument("--circo-archive", type=Path, help="optional official unlabeled2017.zip for exact image-file overlap checks")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--train-per-category", type=int, default=600)
    parser.add_argument("--val-per-category", type=int, default=120)
    args = parser.parse_args()
    if min(args.workers, args.train_per_category, args.val_per_category) < 1:
        parser.error("Counts must be positive")
    prepare(args)
