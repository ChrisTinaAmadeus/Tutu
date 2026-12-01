"""Verify a complete Tutu COCO gallery, index and sampled encoder outputs."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import zipfile
import zlib

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tutu.circo import coco_items, load, save
from tutu.circo_subset import REVISION as ANNOTATION_REVISION
from tutu.clip import ClipEncoder, MODEL, REVISION, FILES, model_dir
from tools.prepare_circo_full import CHUNK, ETAG, SIZE, URL


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def audit(data, index, reference_index=None):
    archive = data / "downloads/unlabeled2017.zip"
    images = data / "COCO2017_unlabeled/unlabeled2017"
    rows = load(index / "catalog.json")
    if rows != coco_items(data, pool=None) or len(rows) != 123403:
        raise ValueError("Catalog differs from full official COCO metadata")
    positions = {r["file"]: pos for pos, r in enumerate(rows)}
    if set(positions) != {p.name for p in images.glob("*.jpg")}:
        raise ValueError("Image directory differs from the catalog")
    checksums = {k: sha256(data / "annotations" / f"{k}.json") for k in ("val", "test")}
    checksums["coco_info"] = sha256(data / "COCO2017_unlabeled/annotations/image_info_unlabeled2017.json")
    checksums["catalog"] = sha256(index / "catalog.json")
    checksums["index"] = sha256(index / "clip.npz")
    weights = {name: sha256(model_dir() / name) for name in FILES}
    if weights != FILES:
        raise ValueError("Local model weights differ from the pinned release")

    with np.load(index / "clip.npz", allow_pickle=False) as saved:
        if (str(saved["model"]), str(saved["revision"])) != (MODEL, REVISION):
            raise ValueError("Unexpected CLIP model")
        if saved["ids"].tolist() != [r["id"] for r in rows]:
            raise ValueError("Index IDs or order differ from the catalog")
        vectors = saved["vectors"]
    if vectors.shape != (len(rows), 512) or not np.isfinite(vectors).all():
        raise ValueError("Invalid vectors")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5, rtol=0.0):
        raise ValueError("Index vectors are not unit normalized")

    multipart, whole, part_count = hashlib.md5(), hashlib.sha256(), 0
    with archive.open("rb") as stream:
        for part in iter(lambda: stream.read(CHUNK), b""):
            multipart.update(hashlib.md5(part).digest())
            whole.update(part)
            part_count += 1
    etag = f"{multipart.hexdigest()}-{part_count}"
    if etag != ETAG or archive.stat().st_size != SIZE:
        raise ValueError("ZIP does not match the official S3 object")
    checksums["archive"] = whole.hexdigest()
    with zipfile.ZipFile(archive) as src:
        members = sorted((e for e in src.infolist() if not e.is_dir()), key=lambda e: e.header_offset)
        names = [Path(e.filename).name for e in members]
        if len(members) != len(rows) or set(names) != set(positions):
            raise ValueError("ZIP members differ from the catalog")
        for name, entry in zip(names, members):
            if zlib.crc32((images / name).read_bytes()) != entry.CRC:
                raise ValueError(f"Extracted CRC mismatch: {name}")

    # Quantized ONNX can depend slightly on batch composition. Match the
    # archive-ordered batches used by index_circo_full for direct re-encoding.
    encoder = ClipEncoder()
    starts = np.linspace(0, (len(names) - 16) // 16, 16, dtype=int) * 16
    smallest_cos, largest_error = 1.0, 0.0
    for start in starts:
        batch_names = names[start:start + 16]
        batch = []
        for name in batch_names:
            with Image.open(images / name) as source:
                batch.append(ImageOps.exif_transpose(source).convert("RGB"))
        fresh = encoder.images(batch)
        original = vectors[[positions[name] for name in batch_names]]
        smallest_cos = min(smallest_cos, float(np.min(np.sum(fresh * original, axis=1))))
        largest_error = max(largest_error, float(np.max(np.abs(fresh - original))))
    if smallest_cos < .999:
        raise ValueError(f"Re-encoded sample failed consistency check: {smallest_cos}")
    result = {
        "official_image_archive": URL, "archive_bytes": SIZE, "archive_s3_etag": etag,
        "circo_annotation_revision": ANNOTATION_REVISION, "model": MODEL, "model_revision": REVISION,
        "model_files_sha256": weights, "index_bytes": (index / "clip.npz").stat().st_size,
        "extracted_jpeg_bytes": sum(e.file_size for e in members),
        "images": len(rows), "dimensions": vectors.shape[1], "dtype": str(vectors.dtype),
        "catalog_matches_official_metadata": True, "extracted_image_crcs_verified": len(members),
        "val_queries": len(load(data / "annotations/val.json")), "test_queries": len(load(data / "annotations/test.json")),
        "vector_norm_range": [float(norms.min()), float(norms.max())],
        "encoding_batch_order": "official ZIP member order, 16 per batch; output rows sorted by COCO ID",
        "reencoded_sample": {
            "images": 16 * len(starts), "archive_order_batch_start_offsets": starts.tolist(),
            "minimum_cosine": smallest_cos, "maximum_absolute_dimension_error": largest_error,
        },
        "sha256": checksums,
        "runtime": {"python": platform.python_version(), "machine": platform.machine(),
                    **{package: version(package) for package in ("numpy", "Pillow", "onnxruntime")}},
    }
    if reference_index is not None:
        by_id = {r["id"]: i for i, r in enumerate(rows)}
        with np.load(reference_index, allow_pickle=False) as previous:
            if (str(previous["model"]), str(previous["revision"])) != (MODEL, REVISION):
                raise ValueError("Reference index uses a different model")
            keys = previous["ids"].tolist()
            if len(set(keys)) != len(keys) or not all(key in by_id for key in keys):
                raise ValueError("Reference index has missing or duplicate image IDs")
            old = previous["vectors"]
            current = vectors[[by_id[key] for key in keys]]
            cosine = np.einsum("ij,ij->i", old, current) / (np.linalg.norm(old, axis=1) * np.linalg.norm(current, axis=1))
            if not np.isfinite(cosine).all():
                raise ValueError("Non-finite similarity with reference index")
            result["overlapping_reference_index"] = {
                "images": len(keys), "sha256": sha256(reference_index), "minimum_cosine": float(cosine.min()),
                "median_cosine": float(np.median(cosine)), "mean_cosine": float(cosine.mean()),
                "lowest_cosine_image_id": keys[int(np.argmin(cosine))],
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference-index", type=Path, help="optional previous subset .npz for cosine comparison")
    args = parser.parse_args()
    result = audit(args.data.expanduser(), args.index_dir.expanduser(), args.reference_index)
    save(result, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
