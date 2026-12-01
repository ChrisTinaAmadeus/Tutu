"""Check Tutu's full-gallery predictions using a local copy of the official CIRCO evaluator.

Requires the official evaluator's Python dependencies (NumPy, Pillow, torch, torchvision).
Only local annotations, COCO metadata and saved rankings are needed; images are not read.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import zipfile
from pathlib import Path


REVISION = "ba9a9346a8840513bc5d0beccdaf6dd0f5c3c6fa"
# Digests of the two imported source files at REVISION (LF line endings).
SOURCE_HASHES = {
    "dataset": "987c4dd2b651a4201f6290bf466bc62e99d156b8058b6a841c600fd8f029f557",
    "evaluation": "71ebd337832c74bed61867e801ed76e0ef52b68c9fd2d6e19c53affdae3c8378",
}
# Hashes of the official annotation arrays in canonical JSON (sorted keys, compact separators).
ANNOTATION_HASHES = {
    "val": "18331486263ab6303736caa5dd2e83dd7d3f378cb676bc1654d926d500190a0e",
    "test": "e78f82bbf248a6bb1e998d22fadeb3a17f1f5e8c75d26dcd7809c4454a7fb14f",
}
COCO_INFO = Path("COCO2017_unlabeled/annotations/image_info_unlabeled2017.json")
GALLERY_IDS_SHA256 = "fa6b6e038b1c5629350010e3f8efe6d198745ac21b81581648c6df386bc484db"
MODES = ("text", "image", "combined")
CUTOFFS = (5, 10, 25, 50)
TOP_K = 50


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_json(data, path):
    try:
        return json.loads(data, object_pairs_hook=unique_keys)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def scorer_directory(path):
    if path.name == "evaluation.py" and path.is_file():
        path = path.parent
    if (path / "src" / "evaluation.py").is_file():
        path = path / "src"
    for name, expected in SOURCE_HASHES.items():
        file = path / f"{name}.py"
        if not file.is_file() or digest(file.read_bytes().replace(b"\r\n", b"\n")) != expected:
            raise ValueError(f"{file} does not match the official CIRCO scorer at {REVISION}")
    return path


def official_scorer(source):
    # The upstream evaluation module imports a sibling using the absolute name "dataset".
    previous = sys.modules.get("dataset")
    try:
        for name in ("dataset", "evaluation"):
            spec = importlib.util.spec_from_file_location(name, source / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if name == "dataset":
                sys.modules[name] = module
        return module.compute_metrics
    except ImportError as exc:
        raise ValueError(f"Cannot import official CIRCO dependencies: {exc}") from exc
    finally:
        if previous is None:
            sys.modules.pop("dataset", None)
        else:
            sys.modules["dataset"] = previous


def query_ids(root, split):
    path = root / "annotations" / f"{split}.json"
    rows = read_json(path.read_bytes(), path)
    canonical = json.dumps(rows, separators=(",", ":"), sort_keys=True).encode()
    if digest(canonical) != ANNOTATION_HASHES[split]:
        raise ValueError(f"{path} differs from the official {split} annotations at {REVISION}")
    return {str(row["id"]) for row in rows}


def gallery_ids(root):
    path = root / COCO_INFO
    metadata = read_json(path.read_bytes(), path)
    images = metadata.get("images") if isinstance(metadata, dict) else None
    if not isinstance(images, list) or len(images) != 123403:
        raise ValueError(f"{path} must contain the full 123403-image COCO unlabeled gallery")
    if any(not isinstance(row, dict) or type(row.get("id")) is not int for row in images):
        raise ValueError(f"Invalid integer image ID in {path}")
    ids = {row["id"] for row in images}
    if digest(",".join(map(str, sorted(ids))).encode()) != GALLERY_IDS_SHA256:
        raise ValueError(f"Candidate IDs in {path} differ from the official gallery")
    return ids


def load_predictions(path, expected_queries, gallery):
    raw = path.read_bytes()
    rankings = read_json(raw, path)
    if not isinstance(rankings, dict) or rankings.keys() != expected_queries:
        raise ValueError(f"{path} must contain all {len(expected_queries)} query IDs exactly once")
    for query, ids in rankings.items():
        if not isinstance(ids, list) or len(ids) != TOP_K:
            raise ValueError(f"{path}, query {query}: expected a list of {TOP_K} image IDs")
        if any(type(image_id) is not int or image_id not in gallery for image_id in ids):
            raise ValueError(f"{path}, query {query}: expected integer IDs from the official gallery")
        if len(set(ids)) != TOP_K:
            raise ValueError(f"{path}, query {query}: duplicate image ID")
    return raw, rankings


def test_zip(raw):
    buffer = io.BytesIO()
    entry = zipfile.ZipInfo("submission.json", (1980, 1, 1, 0, 0, 0))
    entry.create_system = 3
    entry.external_attr = 0o600 << 16
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(entry, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    with zipfile.ZipFile(buffer) as archive:
        if archive.namelist() != [entry.filename] or archive.read(entry.filename) != raw:
            raise ValueError("ZIP did not round-trip the exact test predictions")
    return buffer.getvalue()


def write_output(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_bytes(raw)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def check(args):
    source = scorer_directory(args.circo_source)
    val_dir = args.val_dir or args.predictions_dir / "val"
    test_file = args.test_json or args.predictions_dir / "test.json"
    zip_path = args.zip_output or test_file.with_suffix(".zip")
    val_files = {mode: val_dir / f"{mode}.json" for mode in MODES}
    inputs = [test_file, args.validation, *val_files.values(), args.data / COCO_INFO]
    inputs.extend(source / f"{name}.py" for name in SOURCE_HASHES)
    inputs.extend(args.data / "annotations" / f"{split}.json" for split in ANNOTATION_HASHES)
    outputs = {args.output.resolve(), zip_path.resolve()}
    if len(outputs) != 2 or outputs.intersection(file.resolve() for file in inputs):
        raise ValueError("Report and ZIP outputs need separate paths distinct from all inputs")

    gallery = gallery_ids(args.data)
    val_ids = query_ids(args.data, "val")
    raw_test, test_rankings = load_predictions(test_file, query_ids(args.data, "test"), gallery)
    measured = read_json(args.validation.read_bytes(), args.validation)
    if (not isinstance(measured, dict) or measured.get("queries") != len(val_ids)
            or measured.get("candidates") != len(gallery) or measured.get("full_gallery") is not True
            or not isinstance(measured.get("metrics"), dict) or not measured.get("clip_ranker")):
        raise ValueError(f"{args.validation} must be a full-gallery Tutu validation report")

    compute_metrics = official_scorer(source)
    checks = {}
    for mode, path in val_files.items():
        raw, rankings = load_predictions(path, val_ids, gallery)
        aps, recall, aspects = compute_metrics(args.data, rankings, list(CUTOFFS))
        reference = measured["metrics"].get(mode)
        for k in CUTOFFS:
            key = f"mAP@{k}"
            score = reference.get(key) if isinstance(reference, dict) else None
            if type(score) not in (float, int) or not 0 <= score <= 1:
                raise ValueError(f"{args.validation}: missing or invalid {mode} {key}")
            # Published Tutu metrics are rounded to six decimal places.
            if not math.isclose(aps[k], score, rel_tol=0, abs_tol=0.00000051):
                raise ValueError(f"{mode} {key}: official {aps[k]:.12f} differs from reported {score}")
        checks[mode] = {"prediction_file_sha256": digest(raw), "official_mAP": aps,
                        "official_target_recall": recall, "official_semantic_mAP@10": aspects}

    packed = test_zip(raw_test)
    report = {
        "scorer_repository": "https://github.com/miccunifi/CIRCO", "scorer_revision": REVISION,
        "validation_queries": len(val_ids), "candidates": len(gallery), "clip_ranker": measured["clip_ranker"],
        "validation": checks,
        "test_predictions": {"queries": len(test_rankings), "unique_in_gallery_per_query": TOP_K,
                             "json_sha256": digest(raw_test), "zip_sha256": digest(packed),
                             "zip_entry": "submission.json", "submitted_to_server": False},
    }
    report_bytes = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
    write_output(zip_path, packed)
    write_output(args.output, report_bytes)
    print(f"Verified 12/12 validation mAP values and {len(test_rankings)} × {TOP_K} test IDs.\n"
          f"Local ZIP: {zip_path}\nReport: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--circo-source", type=Path, required=True,
                        help="official checkout, its src directory, or src/evaluation.py")
    parser.add_argument("--data", type=Path, required=True, help="official CIRCO data root")
    parser.add_argument("--validation", type=Path, required=True, help="Tutu full-gallery evaluation report JSON")
    parser.add_argument("--predictions-dir", type=Path, help="directory containing val/{text,image,combined}.json and test.json")
    parser.add_argument("--val-dir", type=Path, help="override the directory containing the three validation rankings")
    parser.add_argument("--test-json", type=Path, help="override the path to test predictions")
    parser.add_argument("--zip-output", type=Path, help="test ZIP output (default: alongside the test JSON)")
    parser.add_argument("--output", type=Path, required=True, help="write the official validation check JSON here")
    args = parser.parse_args()
    if args.predictions_dir is None and (args.val_dir is None or args.test_json is None):
        parser.error("supply --predictions-dir, or both --val-dir and --test-json")
    try:
        check(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")


if __name__ == "__main__":
    main()
