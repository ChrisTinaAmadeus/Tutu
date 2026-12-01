"""Optional Chinese text encoder aligned to the existing CLIP ViT-B/32 image index."""
import os
import platform

import numpy as np

from .clip import download_weights, model_dir, unit

MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
REVISION = "58edf8cada9e398793dca955574a48cbb7f18be2"
ARM = platform.machine().lower() in ("arm64", "aarch64")
ENCODER = "onnx/model_qint8_arm64.onnx" if ARM else "onnx/model_quint8_avx2.onnx"
PROJECTION = "2_Dense/model.safetensors"
FILES = {
    "tokenizer.json": "5b4e1a8171c81dfd666ae40265b9530c6e0b3d53923fe8ac493dcc84229adf81",
    ENCODER: ("3bed77e83926519660b5c0833cb3321cfde952331edec4f7d501c7d384b8a8a7" if ARM else
              "fbc8fbeaa5237d96bd1bf430057c70d34de8334a463e933a5faa305f6caeed9c"),
    PROJECTION: "d12568dc7300970a4d3dbb49068ad16cd89b99840b74b026f8e48071e9414f74",
}


def directory():
    return model_dir() / ("multilingual-" + REVISION[:8])


def installed_model():
    root = directory()
    return root if all((root / name).is_file() for name in FILES) else None


class ChineseTextEncoder:
    def __init__(self, root):
        import onnxruntime as ort
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        self.session = ort.InferenceSession(str(root / ENCODER), options, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        self.projection = load_file(str(root / PROJECTION))["linear.weight"]

    def encode(self, text):
        encoding = self.tokenizer.encode(text)
        ids = np.asarray([encoding.ids], dtype=np.int64)
        mask = np.asarray([encoding.attention_mask], dtype=np.int64)
        hidden = self.session.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})[0][0]
        # The published Sentence Transformers pipeline mean-pools valid tokens, then projects to 512d.
        pooled = hidden[mask[0].astype(bool)].mean(axis=0)
        return unit(self.projection @ pooled)


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description="下载并校验适用于 Tutu CLIP 图库的中文文本编码器。").parse_args()
    print(download_weights(MODEL, REVISION, FILES, directory()))
