"""Image-only, text-only and composed ranking over a fixed catalogue."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .clip import ClipEncoder, MODEL, REVISION, unit
from .clip_ranking import (
    DEFAULT_RANKER, RANKER_OPTIONS, TRAINED_RANKER, ContrastivePhotoQuery, combined_clip_scores, ranker_for_text,
)
from .demo_search import DemoSearch
from .ranking import top_indices


def appearance(image):
    """Square-root color histograms plus a coarse spatial RGB signature."""
    small = ImageOps.exif_transpose(image).convert("RGB").resize((48, 48), Image.Resampling.BILINEAR)
    hsv = np.asarray(small.convert("HSV"), dtype=np.int32)
    colors = (hsv[:, :, 0] // 32) * 16 + (hsv[:, :, 1] // 64) * 4 + hsv[:, :, 2] // 64
    hist = np.bincount(colors.ravel(), minlength=128) / colors.size
    rgb = np.asarray(small, dtype=np.float32) / 255
    layout = rgb.reshape(4, 12, 4, 12, 3).mean(axis=(1, 3)).ravel()
    return unit(np.concatenate([np.sqrt(hist), .55 * unit(layout)]).astype(np.float32))


class RetrievalEngine:
    def __init__(self, items, image_dir, clip_index=None, *, clip_ranker=None, composition_model=None):
        if clip_ranker is not None and (clip_ranker not in RANKER_OPTIONS or clip_index is None):
            raise ValueError("选择 CLIP 排序算法时需要有效的算法名称和 CLIP 索引。")
        self.clip_ranker = clip_ranker or DEFAULT_RANKER
        self.fusion = None
        if composition_model is not None:
            if clip_index is None or self.clip_ranker != DEFAULT_RANKER:
                raise ValueError("加载监督融合模型需要 CLIP 索引，并使用自动语言选择。")
            from .trained_fusion import TrainedFusion
            self.fusion = TrainedFusion.load(composition_model)
            self.clip_ranker = TRAINED_RANKER
        self.ids = [str(row["id"]) for row in items]
        self.positions = {key: i for i, key in enumerate(self.ids)}
        if not items or len(self.positions) != len(items):
            raise ValueError("图库需要至少一张图片，每张图片的 ID 必须唯一。")
        self.clip = None
        if clip_index is not None:
            with np.load(clip_index, allow_pickle=False) as saved:
                if str(saved["model"]) != MODEL or str(saved["revision"]) != REVISION:
                    raise ValueError("索引模型与当前编码器不匹配。")
                if saved["ids"].tolist() != self.ids:
                    raise ValueError("索引与图库清单的图片 ID 或顺序不一致，请重建索引。")
                self.visual = saved["vectors"]
            if self.visual.shape != (len(items), 512) or not np.isfinite(self.visual).all():
                raise ValueError("CLIP 索引维度或数值无效。")
            self.clip = ClipEncoder()
            self.contrastive = (ContrastivePhotoQuery(self.clip, self.visual)
                                if self.clip_ranker != "feedback-v1" else None)
            setting = "按查询选择图文排序" if self.clip_ranker == DEFAULT_RANKER else self.clip_ranker
            self.backend = f"CLIP ViT-B/32 · INT8 · {setting}"
            return
        self.backend = "双语标签 + 图像特征"
        self.demo = DemoSearch(items)
        vectors = []
        for row in items:
            with Image.open(Path(image_dir) / row["file"]) as source:
                vectors.append(appearance(source))
        self.visual = np.stack(vectors)

    def search_method(self, mode, uploaded=False, *, text=""):
        """Describe the method used by this search; backend names the catalogue configuration."""
        if mode == "combined":
            if self.clip:
                return f"CLIP ViT-B/32 · INT8 · {ranker_for_text(self.clip_ranker, text)}"
            return self.backend
        if self.clip:
            similarity = "图像向量余弦相似度" if mode == "image" else "文图向量余弦相似度"
            return f"CLIP ViT-B/32 · {similarity}"
        if mode == "text":
            return "双语标签匹配与 TF-IDF"
        return "颜色与空间布局相似度" if uploaded else "图库描述与图像外观相似度"

    def search(self, text="", ref_id=None, upload=None, mode="combined", limit=24, exclude_reference=True):
        if mode not in {"combined", "text", "image"} or limit < 1:
            raise ValueError("无效检索模式或返回数量。")
        position = None if ref_id is None else self.positions[str(ref_id)]
        if mode != "image" and not text.strip():
            raise ValueError("请输入文字要求。")
        if mode != "text" and position is None and upload is None:
            raise ValueError("请选择或上传参考图片。")
        if position is not None and upload is not None:
            raise ValueError("每次搜索只能使用一张参考图。")
        reference = None
        if mode != "text":
            if position is not None:
                reference = self.visual[position]
            else:
                if isinstance(upload, (bytes, bytearray)):
                    with Image.open(BytesIO(upload)) as source:
                        upload = ImageOps.exif_transpose(source).convert("RGB")
                reference = self.clip.images([upload])[0] if self.clip else appearance(upload)
        if self.clip:
            if mode == "image":
                scores = self.visual @ reference
            else:
                query = self.clip.text(text)
                if mode == "combined":
                    method = ranker_for_text(self.clip_ranker, text)
                    if method != "feedback-v1":
                        query = self.contrastive.encode(text, query)
                    if method == TRAINED_RANKER:
                        scores = self.fusion.scores(self.visual, reference, query, self.contrastive.gallery_mean, position)
                    else:
                        scores = combined_clip_scores(self.visual, reference, query, position)
                else:
                    scores = self.visual @ query
        else:
            visual = self.visual @ reference if reference is not None else None
            scores = self.demo.scores(text, mode, position, visual)
            if scores is None:
                return []
        omit_reference = exclude_reference and position is not None
        order = top_indices(scores, limit + int(omit_reference))
        if omit_reference:
            order = order[order != position]
        return [{"id": self.ids[i], "score": float(scores[i])} for i in order[:limit]]
