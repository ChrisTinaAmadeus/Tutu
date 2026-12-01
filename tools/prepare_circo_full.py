"""Download and verify official CIRCO metadata and COCO 2017 unlabeled photos.

The image archive supports resumable 8 MiB ranges. Keep the cache directory
between runs. Each completed part carries an MD5 digest; their combined S3
multipart ETag and every extracted JPEG's ZIP CRC are verified.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time
import urllib.request
import zipfile
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tutu.circo_subset import COCO, REVISION, fetch

URL = COCO + "/zips/unlabeled2017.zip"
SIZE = 20126613414
CHUNK = 8 * 1024 ** 2
PARTS = (SIZE + CHUNK - 1) // CHUNK
ETAG = "9a34e756dff70baa95970d77d1f9ccb7-2400"


def check_etag(hex_digests):
    digests = b"".join(bytes.fromhex(value) for value in hex_digests)
    if f"{hashlib.md5(digests).hexdigest()}-{PARTS}" != ETAG:
        raise ValueError("COCO archive failed its published S3 multipart ETag check")


def write_atomic(path, content):
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(content)
            out.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def get_part(archive, markers, part):
    start, end = part * CHUNK, min((part + 1) * CHUNK, SIZE)
    marker = markers / str(part)
    with archive.open("r+b") as out:
        if marker.exists():
            out.seek(start)
            digest = hashlib.md5(out.read(end - start)).hexdigest()
            if digest == marker.read_text():
                return digest
        request = urllib.request.Request(f"{URL}?tutu-range={start}", headers={
            "Range": f"bytes={start}-{end - 1}", "If-Match": f'"{ETAG}"',
        })
        for attempt in range(6):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end-1}/{SIZE}":
                        raise ValueError("Server returned an unexpected byte range")
                    if response.headers.get("ETag", "").strip('"') != ETAG:
                        raise ValueError("COCO archive ETag changed")
                    data = response.read(end - start + 1)
                if len(data) != end - start:
                    raise OSError("Incomplete range")
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(min(2 ** attempt, 8))
        out.seek(start)
        out.write(data)
        out.flush()
        digest = hashlib.md5(data).hexdigest()
    write_atomic(marker, digest.encode())
    return digest


def prepare_metadata(root):
    for split in ("val", "test"):
        url = f"https://raw.githubusercontent.com/miccunifi/CIRCO/{REVISION}/annotations/{split}.json"
        fetch(url, root / "annotations" / f"{split}.json")
    coco = root / "COCO2017_unlabeled"
    info = coco / "annotations/image_info_unlabeled2017.json"
    if not info.exists():
        archive = coco / "image_info_unlabeled2017.zip"
        fetch(f"{COCO}/annotations/image_info_unlabeled2017.zip", archive)
        with zipfile.ZipFile(archive) as src:
            content = src.read("annotations/image_info_unlabeled2017.json")
        info.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(info, content)
    filenames = {record["file_name"] for record in json.loads(info.read_text())["images"]}
    if len(filenames) != 123403:
        raise ValueError("Unexpected image count in official COCO metadata")
    return filenames


def extract(archive, futures, dest, filenames):
    # S3 ranges include local headers and at most a few extra ZIP fields.
    with zipfile.ZipFile(archive) as source:
        entries = sorted((e for e in source.infolist() if not e.is_dir()), key=lambda e: e.header_offset)
        expected = {"unlabeled2017/" + filename for filename in filenames}
        if {e.filename for e in entries} != expected or len(entries) != len(expected):
            raise ValueError("Image archive differs from official catalog")
        dest.mkdir(parents=True, exist_ok=True)
        for i, entry in enumerate(entries):
            path = dest / entry.filename.split("/")[1]
            if path.is_file() and path.stat().st_size == entry.file_size and zlib.crc32(path.read_bytes()) == entry.CRC:
                continue
            if futures:
                end = entries[i + 1].header_offset if i + 1 < len(entries) else source.start_dir
                for part in range(entry.header_offset // CHUNK, (end - 1) // CHUNK + 1):
                    futures[part].result()
            write_atomic(path, source.read(entry))
            if (i + 1) % 5000 == 0:
                print(f"{i + 1}/{len(entries)} images extracted", flush=True)


def prepare(root, workers):
    filenames = prepare_metadata(root)
    downloads = root / "downloads"
    downloads.mkdir(exist_ok=True)
    dest = root / "COCO2017_unlabeled/unlabeled2017"
    archive = downloads / "unlabeled2017.zip"
    if archive.exists():
        if archive.stat().st_size != SIZE:
            raise ValueError("The cached ZIP has an invalid size")
        with archive.open("rb") as stream:
            check_etag(hashlib.md5(part).hexdigest() for part in iter(lambda: stream.read(CHUNK), b""))
        extract(archive, None, dest, filenames)
        return
    partial = downloads / "unlabeled2017.zip.partial"
    markers = downloads / "range-md5"
    markers.mkdir(exist_ok=True)
    if not partial.exists():
        with partial.open("xb") as out:
            out.truncate(SIZE)
    if partial.stat().st_size != SIZE:
        raise ValueError(f"Unexpected file length for {partial}")
    # Download the central directory first to start extracting while other
    # ranges are in flight. Archive entries are read in their physical order.
    ordered = [*range(PARTS - 4, PARTS), *range(PARTS - 4)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {part: pool.submit(get_part, partial, markers, part) for part in ordered}
        try:
            for part in ordered[:4]:
                futures[part].result()
            extract(partial, futures, dest, filenames)
            check_etag(futures[i].result() for i in range(PARTS))
        except BaseException:
            for task in futures.values():
                task.cancel()
            raise
    partial.replace(archive)
    print(f"Verified {SIZE} bytes and {len(filenames)} images", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--metadata-only", action="store_true", help="download annotations and gallery IDs only")
    args = parser.parse_args()
    if not 1 <= args.workers <= 64:
        parser.error("--workers must be between 1 and 64")
    if args.metadata_only:
        names = prepare_metadata(args.data.expanduser())
        print(f"Verified metadata for {len(names)} images")
    else:
        prepare(args.data.expanduser(), args.workers)
