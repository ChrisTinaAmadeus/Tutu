"""Local HTTP service for the gallery and composed-image search."""
import argparse
import base64
import binascii
import hashlib
import json
import logging
import math
import mimetypes
import os
import re
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from itertools import islice
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

from PIL import Image, ImageOps, UnidentifiedImageError

from .clip_ranking import RANKER_OPTIONS
from .retrieval import RetrievalEngine

ROOT = Path(__file__).resolve().parents[1]
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_BODY_BYTES = MAX_IMAGE_BYTES * 4 // 3 + 64 * 1024
MAX_PIXELS = 30_000_000
IMAGE_TYPES = {"JPEG", "PNG", "WEBP"}
LOGGER = logging.getLogger(__name__)


class RequestError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def decode_upload(value):
    if not isinstance(value, str):
        raise RequestError("请上传 JPG、PNG 或 WebP 图片。")
    header, sep, payload = value.partition(",")
    if not sep or not re.fullmatch(r"data:image/(?:jpeg|png|webp);base64", header, re.I):
        raise RequestError("请选择 JPG、PNG 或 WebP 格式的图片。")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise RequestError("图片数据不完整，请重新选择图片。") from exc
    if len(raw) > MAX_IMAGE_BYTES:
        raise RequestError("图片超过 10 MB，请压缩后重试。", 413)
    try:
        with Image.open(BytesIO(raw)) as original:
            if original.format not in IMAGE_TYPES:
                raise RequestError("图片格式不受支持，请上传 JPG、PNG 或 WebP。")
            if original.width * original.height > MAX_PIXELS:
                raise RequestError("图片超过 3000 万像素，请缩小后重试。", 413)
            original.load()
            return ImageOps.exif_transpose(original).convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise RequestError("无法读取图片，请选择可正常打开的图片。") from exc


class Workspace:
    def __init__(self, manifest, image_dir, clip_index=None, clip_ranker=None, composition_model=None):
        self.image_dir = Path(image_dir).resolve()
        with open(manifest, encoding="utf-8") as stream:
            records = json.load(stream)
        if isinstance(records, dict):
            records = records["items"]
        if not isinstance(records, list) or not records:
            raise ValueError("图库清单必须包含至少一张图片。")
        self.items = {}
        self.image_paths = {}
        categories = {}
        for row in records:
            key = str(row["id"])
            rel = Path(row["file"])
            if not key or "/" in key or key in self.items or rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"图库清单中有重复 ID 或无效路径：{key}")
            row["id"] = key
            title = row.get("title") or f"COCO {key}"
            category = row.get("category") or "图库"
            row.setdefault("description", row.get("caption", ""))
            self.items[key] = {
                name: row[name] for name in (
                    "description", "caption", "width", "height", "author", "attribution", "license", "license_url"
                ) if row.get(name)
            }
            self.items[key].update(
                id=key, title=title, category=category, tags=row.get("tags", []),
                image_url="/media/" + quote(key, safe=""),
                source_url=row.get("source_url") or row.get("source") or "",
            )
            self.image_paths[key] = self.image_dir / rel
            categories[category] = None
        self.categories = list(categories)
        gallery_key = json.dumps(sorted((row["id"], row["file"]) for row in records),
                                 ensure_ascii=False, separators=(",", ":"))
        self.catalog_id = hashlib.sha256(gallery_key.encode()).hexdigest()[:24]
        self.engine = RetrievalEngine(records, self.image_dir, clip_index=clip_index, clip_ranker=clip_ranker,
                                      composition_model=composition_model)
        self.search_lock = threading.Lock()

    def catalog(self, params=None):
        params = params or {}
        try:
            start = int(params.get("offset", ["0"])[0])
            limit = int(params.get("limit", ["120"])[0])
        except ValueError as exc:
            raise RequestError("请输入有效的分页参数。") from exc
        if start < 0 or not 1 <= limit <= 120:
            raise RequestError("起始位置须为非负数，每页可显示 1 到 120 张。")
        category = params.get("category", [""])[0]
        term = params.get("q", [""])[0].strip().casefold()
        rows = self.items.values()
        if category or term:
            rows = [row for row in rows
                    if (not category or row["category"] == category)
                    and (not term or self.matches(row, term))]
        page = list(islice(rows, min(start, len(rows)), min(start + limit, len(rows))))
        return dict(items=page, categories=self.categories, total=len(self.items),
                    match_count=len(rows), backend=self.engine.backend, catalog_id=self.catalog_id)

    @staticmethod
    def matches(row, term):
        values = [row["id"], row["title"], row.get("description", ""), *row["tags"]]
        return any(term in str(value).casefold() for value in values)

    def search(self, data):
        if not isinstance(data, dict):
            raise RequestError("查询必须是 JSON 对象。")
        mode = data.get("mode", "combined")
        if mode not in ("combined", "image", "text"):
            raise RequestError("请选择图文组合、仅图片或仅文字模式。")
        query = data.get("text", "")
        if not isinstance(query, str) or len(query) > 2000:
            raise RequestError("请输入不超过 2000 字的文字要求。")
        query = query.strip()
        if mode != "image" and not query:
            raise RequestError("请先输入文字要求。")
        ref = data.get("reference_id")
        upload = data.get("image")
        if ref is not None and (type(ref) not in (str, int) or str(ref) not in self.items):
            raise RequestError("参考图已不在当前图库，请重新选择。")
        if ref is not None and upload:
            raise RequestError("每次搜索请选择一张参考图。")
        if mode != "text" and ref is None and not upload:
            raise RequestError("请选择或上传一张参考图。")
        limit = data.get("limit", 48)
        if type(limit) is not int or not 1 <= limit <= 120:
            raise RequestError("返回数量必须在 1 到 120 之间。")
        image = decode_upload(upload) if upload and mode != "text" else None
        started = time.perf_counter()
        with self.search_lock:
            hits = self.engine.search(text=query if mode != "image" else "",
                                      ref_id=str(ref) if ref is not None and mode != "text" else None,
                                      upload=image, mode=mode, limit=limit)
        elapsed = (time.perf_counter() - started) * 1000
        results = []
        for hit in hits:
            score = float(hit["score"])
            results.append(dict(self.items[str(hit["id"])], score=score if math.isfinite(score) else 0))
        return dict(items=results, elapsed_ms=round(elapsed, 2),
                    backend=self.engine.search_method(mode, uploaded=image is not None, text=query))


def handler_for(workspace, web_dir):
    web_dir = Path(web_dir).resolve()

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, data, status=200):
            body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def end_headers(self):
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            super().end_headers()

        def serve_file(self, path):
            if not path or not path.is_file():
                self.send_json({"error": "没有找到该文件。"}, 404)
                return
            with path.open("rb") as stream:
                size = os.fstat(stream.fileno()).st_size
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(str(path))[0] or "application/octet-stream")
                self.send_header("Content-Length", str(size))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                if self.command != "HEAD":
                    shutil.copyfileobj(stream, self.wfile)

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            path = unquote(urlsplit(self.path).path)
            if path == "/api/catalog":
                try:
                    response = workspace.catalog(parse_qs(urlsplit(self.path).query))
                except RequestError as exc:
                    self.send_json({"error": str(exc)}, exc.status)
                    return
                self.send_json(response)
            elif path.startswith("/media/"):
                self.serve_file(workspace.image_paths.get(path[len("/media/"):]))
            else:
                candidate = (web_dir / (path.lstrip("/") or "index.html")).resolve()
                self.serve_file(candidate if web_dir in candidate.parents else None)

        def do_POST(self):
            if urlsplit(self.path).path != "/api/search":
                self.send_json({"error": "没有找到该接口。"}, 404)
                return
            try:
                content_type = self.headers.get_content_type()
                if content_type != "application/json":
                    raise RequestError("请使用 JSON 格式提交查询。", 415)
                try:
                    length = int(self.headers.get("Content-Length", ""))
                except ValueError as exc:
                    raise RequestError("请求长度无效。", 411) from exc
                if length <= 0 or length > MAX_BODY_BYTES:
                    raise RequestError("请求为空或超过上传大小限制。", 413)
                try:
                    payload = json.loads(self.rfile.read(length))
                except (ValueError, UnicodeDecodeError, RecursionError) as exc:
                    raise RequestError("查询内容不是有效的 JSON。") from exc
                response = workspace.search(payload)
            except RequestError as exc:
                self.send_json({"error": str(exc)}, exc.status)
                return
            except Exception:
                LOGGER.exception("Search failed")
                self.send_json({"error": "检索暂时不可用，请查看服务日志后重试。"}, 500)
                return
            self.send_json(response)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Tutu 图文组合素材检索工作台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--catalog", type=Path, default=os.environ.get("TUTU_CATALOG", ROOT / "gallery/catalog.json"))
    parser.add_argument("--image-dir", type=Path, default=os.environ.get("TUTU_IMAGE_DIR"))
    parser.add_argument("--clip-index", type=Path, default=os.environ.get("TUTU_CLIP_INDEX"))
    parser.add_argument("--clip-ranker", choices=RANKER_OPTIONS, default=os.environ.get("TUTU_CLIP_RANKER"))
    parser.add_argument("--composition-model", type=Path, help="用于英文图文检索的监督融合模型 NPZ")
    args = parser.parse_args()
    try:
        workspace = Workspace(args.catalog, args.image_dir or args.catalog.parent, args.clip_index,
                              args.clip_ranker, args.composition_model)
        server = ThreadingHTTPServer((args.host, args.port), handler_for(workspace, ROOT / "web"))
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Tutu 启动失败：{exc}\n")
    print(f"Tutu  http://{args.host}:{server.server_port}  |  {len(workspace.items)} 张素材  |  {workspace.engine.backend}", flush=True)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
