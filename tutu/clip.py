"""Pinned CLIP ViT-B/32 ONNX encoders and a portable, normalized gallery index."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
import urllib.request

import numpy as np
from PIL import Image, ImageOps

MODEL = "Xenova/clip-vit-base-patch32"
REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523"
FILES = {
    "tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    "onnx/text_model_quantized.onnx": "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    "onnx/vision_model_quantized.onnx": "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
}
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def model_dir():
    return Path(os.environ.get("TUTU_MODEL_DIR", Path.home() / ".cache/tutu/clip-b32-6b7c523")).expanduser()


def download_model():
    return download_weights(MODEL, REVISION, FILES, model_dir())


def download_weights(model, revision, files, directory):
    for name, checksum in files.items():
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == checksum:
            continue
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
            tmp = Path(out.name)
        try:
            url = f"https://huggingface.co/{model}/resolve/{revision}/{name}"
            with urllib.request.urlopen(url, timeout=120) as source, tmp.open("wb") as out:
                shutil.copyfileobj(source, out)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != checksum:
                raise RuntimeError(f"模型文件校验失败：{name}")
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    return directory


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-8)


def pixels(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    new_size = ((224 * width // min(width, height)), (224 * height // min(width, height)))
    left, top = (new_size[0] - 224) // 2, (new_size[1] - 224) // 2
    if max(new_size) > 4096:
        # Map the output crop back to source coordinates to avoid materializing a panorama.
        sx, sy = width / new_size[0], height / new_size[1]
        crop = (left * sx, top * sy, (left + 224) * sx, (top + 224) * sy)
        image = image.resize((224, 224), Image.Resampling.BICUBIC, box=crop)
    else:
        image = image.resize(new_size, Image.Resampling.BICUBIC)
        image = image.crop((left, top, left + 224, top + 224))
    values = (np.asarray(image, dtype=np.float32) / 255 - MEAN) / STD
    return values.transpose(2, 0, 1)


class ClipEncoder:
    def __init__(self):
        from .multilingual import installed_model
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError("CLIP 后端需要 requirements-clip.txt 中的依赖。") from exc
        root = model_dir()
        if any(not (root / f).is_file() for f in FILES):
            raise RuntimeError("找不到 CLIP 权重；请运行 python -m tutu.circo model。")
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        self.sessions = {
            kind: ort.InferenceSession(str(root / f"onnx/{kind}_model_quantized.onnx"), options,
                                       providers=["CPUExecutionProvider"])
            for kind in ("vision", "text")
        }
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=77)
        self.chinese_model_dir = installed_model()
        self.chinese_encoder = None

    def images(self, images):
        batch = np.stack([pixels(image) for image in images])
        return unit(self.sessions["vision"].run(["image_embeds"], {"pixel_values": batch})[0])

    def text(self, text):
        if self.chinese_model_dir and re.search(r"[\u3400-\u9fff]", text):
            if self.chinese_encoder is None:
                from .multilingual import ChineseTextEncoder
                self.chinese_encoder = ChineseTextEncoder(self.chinese_model_dir)
            return self.chinese_encoder.encode(text)
        ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
        return unit(self.sessions["text"].run(["text_embeds"], {"input_ids": ids})[0])[0]


def build_index(items, image_dir, output, batch_size=16):
    if not items or batch_size < 1:
        raise ValueError("图库不能为空且 batch size 必须大于零。")
    encoder = ClipEncoder()
    vectors = np.empty((len(items), 512), dtype=np.float32)
    for start in range(0, len(items), batch_size):
        batch = []
        for row in items[start:start + batch_size]:
            with Image.open(Path(image_dir) / row["file"]) as image:
                batch.append(ImageOps.exif_transpose(image).convert("RGB"))
        vectors[start:start + len(batch)] = encoder.images(batch)
        if (start // batch_size) % 20 == 0 or start + len(batch) == len(items):
            print(f"{start + len(batch)}/{len(items)} images indexed", flush=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with temp.open("wb") as stream:
            np.savez(stream, ids=np.array([str(row["id"]) for row in items]),
                     vectors=vectors, model=MODEL, revision=REVISION)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
