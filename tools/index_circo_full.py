"""Build a restartable Tutu CLIP index for the complete COCO archive."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time
import zipfile

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tutu.circo import coco_items, save
from tutu.clip import ClipEncoder, MODEL, REVISION

BATCH = 16
BLOCK = 512
ENCODER = None


def open_encoder():
    global ENCODER
    ENCODER = ClipEncoder()


def block(path, filenames, images, wait):
    if path.exists():
        try:
            data = np.load(path, allow_pickle=False)
            if (data.shape == (len(filenames), 512) and data.dtype == np.float32
                    and np.allclose(np.linalg.norm(data, axis=1), 1.0, rtol=0.0, atol=1e-5)):
                return len(filenames)
        except (OSError, ValueError, EOFError):
            pass  # Retry a damaged local checkpoint from verified source images.
    vectors = np.empty((len(filenames), 512), dtype=np.float32)
    for start in range(0, len(filenames), BATCH):
        batch = []
        for filename in filenames[start:start + BATCH]:
            photo = images / filename
            if wait:
                deadline = time.monotonic() + 1800
                while not photo.exists() and time.monotonic() < deadline:
                    time.sleep(.5)
            with Image.open(photo) as source:
                batch.append(ImageOps.exif_transpose(source).convert("RGB"))
        vectors[start:start + len(batch)] = ENCODER.images(batch)
    if not np.isfinite(vectors).all():
        raise ValueError(f"Non-finite vectors in {path}")
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        np.save(out, vectors)
    tmp.replace(path)
    return len(filenames)


def build(root, index_dir, workers, wait):
    archive = root / "downloads/unlabeled2017.zip"
    if not archive.exists() and wait:
        archive = archive.with_suffix(".zip.partial")
    with zipfile.ZipFile(archive) as src:
        # This fixed order allows download/extraction and inference to overlap.
        files = [Path(e.filename).name for e in sorted(src.infolist(), key=lambda e: e.header_offset) if not e.is_dir()]
    rows = coco_items(root, pool=None)
    if len(rows) != 123403 or sorted(files) != sorted(r["file"] for r in rows):
        raise ValueError("Archive and COCO metadata IDs do not match")
    file_hash = hashlib.sha256("\n".join(files).encode()).hexdigest()
    source_hash = hashlib.sha256((Path(__file__).resolve().parents[1] / "tutu/clip.py").read_bytes()).hexdigest()
    shard_dir = index_dir / f"blocks-{REVISION[:8]}-{file_hash[:8]}-{source_hash[:8]}-b{BATCH}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    images = root / "COCO2017_unlabeled/unlabeled2017"
    groups = [(shard_dir / f"{start:06}.npy", files[start:start + BLOCK]) for start in range(0, len(files), BLOCK)]
    with ProcessPoolExecutor(workers, initializer=open_encoder) as pool:
        tasks = [pool.submit(block, path, names, images, wait) for path, names in groups]
        done = 0
        try:
            for task in as_completed(tasks):
                done += task.result()
                print(f"{done}/{len(rows)} images indexed", flush=True)
        except BaseException:
            for task in tasks:
                task.cancel()
            raise
    positions = {r["file"]: i for i, r in enumerate(rows)}
    vectors = np.empty((len(rows), 512), dtype=np.float32)
    for path, names in groups:
        vectors[[positions[name] for name in names]] = np.load(path, allow_pickle=False)
    with NamedTemporaryFile(dir=index_dir, delete=False) as out:
        tmp = Path(out.name)
        np.savez(out, ids=np.array([r["id"] for r in rows]), vectors=vectors, model=MODEL, revision=REVISION)
    tmp.replace(index_dir / "clip.npz")
    save(rows, index_dir / "catalog.json")
    print(f"Saved {index_dir / 'clip.npz'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--wait-for-images", action="store_true",
                        help="allow indexing after the downloader has made the ZIP directory readable")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    build(args.data.expanduser(), args.index_dir.expanduser(), args.workers, args.wait_for_images)
