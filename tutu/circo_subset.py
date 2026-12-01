"""Download a reproducible, reduced validation gallery from the official sources."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import shutil
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

COCO = "https://s3.amazonaws.com/images.cocodataset.org"
REVISION = "ba9a9346a8840513bc5d0beccdaf6dd0f5c3c6fa"


def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=45) as source, tmp.open("wb") as out:
                    shutil.copyfileobj(source, out)
                    if source.length not in (0, None):
                        raise OSError(f"Incomplete download: {url}")
                tmp.replace(path)
                return
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)
    finally:
        tmp.unlink(missing_ok=True)


def prepare(root, distractors=256, workers=12):
    coco = root / "COCO2017_unlabeled"
    queries = root / "annotations" / "val.json"
    fetch(f"https://raw.githubusercontent.com/miccunifi/CIRCO/{REVISION}/annotations/val.json", queries)
    info = coco / "annotations" / "image_info_unlabeled2017.json"
    if not info.is_file():
        archive = coco / "image_info_unlabeled2017.zip"
        fetch(f"{COCO}/annotations/image_info_unlabeled2017.zip", archive)
        with zipfile.ZipFile(archive) as z:
            data = z.read("annotations/image_info_unlabeled2017.json")
        info.parent.mkdir(parents=True, exist_ok=True)
        info.write_bytes(data)
    rows = json.loads(queries.read_text())
    ids = {int(i) for row in rows for i in (row["reference_img_id"], *row["gt_img_ids"])}
    all_ids = {img["id"] for img in json.loads(info.read_text())["images"]}
    if not ids <= all_ids or not 0 <= distractors <= len(all_ids - ids):
        raise ValueError("Invalid validation gallery or distractor count")
    # Stable ordering across Python versions and independent of annotation order.
    def sample_key(image_id):
        return hashlib.sha256(f"tutu-v1:{image_id}".encode()).digest()
    ids.update(sorted(all_ids - ids, key=sample_key)[:distractors])
    def download(image_id):
        filename = f"{image_id:012}.jpg"
        fetch(f"{COCO}/unlabeled2017/{filename}", coco / "unlabeled2017" / filename)
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(download, sorted(ids)), 1):
            if n % 250 == 0:
                print(f"{n}/{len(ids)} images", flush=True)
    pool_path = root / "validation-pool.json"
    pool_path.write_text(json.dumps(sorted(ids)) + "\n")
    print(f"{len(rows)} queries, {len(ids)} candidate images → {pool_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--distractors", type=int, default=256)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    prepare(args.data, args.distractors, args.workers)
