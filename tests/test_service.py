"""Exercise the real HTTP entry points without downloading models or datasets."""
import base64
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

import numpy as np
from PIL import Image

from tutu.clip import MODEL, REVISION
from tutu.server import ROOT, Workspace, handler_for


class SearchServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        folder = Path(cls.temp.name)
        rows = []
        for key, title, color in [
            ("grass", "草地上的狗", "green"),
            ("water", "水里游泳的狗", "blue"),
            ("cycle", "街道上的自行车", "gray"),
        ]:
            Image.new("RGB", (40, 30), color).save(folder / f"{key}.jpg")
            rows.append(dict(id=key, file=f"{key}.jpg", title=title,
                             tags=[title], category="素材", description=title))
        manifest = folder / "catalog.json"
        manifest.write_text(json.dumps(rows), encoding="utf-8")
        workspace = Workspace(manifest, folder)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(workspace, ROOT / "web"))
        cls.addClassCleanup(cls.server.server_close)
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"
        thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(cls.server.shutdown)

    def search(self, **payload):
        req = Request(self.url + "/api/search", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=5) as response:
            return json.load(response)

    def test_browse_then_refine(self):
        with urlopen(self.url + "/api/catalog", timeout=5) as response:
            catalog = json.load(response)
        self.assertEqual(catalog["total"], 3)
        with urlopen(self.url + catalog["items"][0]["image_url"], timeout=5) as photo:
            self.assertEqual(photo.headers.get_content_type(), "image/jpeg")
            self.assertEqual(Image.open(BytesIO(photo.read())).size, (40, 30))
        for mode in ["text", "combined", "image"]:
            with self.subTest(mode=mode):
                result = self.search(text="水里游泳的狗", mode=mode,
                                     reference_id="grass" if mode != "text" else None, limit=2)
                self.assertEqual(len(result["items"]), 2)
                names = dict(text="双语标签匹配与 TF-IDF", combined=catalog["backend"], image="图库描述与图像外观相似度")
                self.assertEqual(result["backend"], names[mode])
                self.assertGreaterEqual(result["elapsed_ms"], 0)
                if mode != "text":
                    self.assertNotIn("grass", [hit["id"] for hit in result["items"]])
                if mode != "image":
                    self.assertEqual(result["items"][0]["id"], "water")
        next_ref = result["items"][0]["id"]
        follow_up = self.search(mode="combined", reference_id=next_ref, text="自行车")
        self.assertNotIn(next_ref, [item["id"] for item in follow_up["items"]])

    def test_upload_and_invalid_requests(self):
        picture = BytesIO()
        Image.new("RGB", (24, 24), "blue").save(picture, "PNG")
        data_url = "data:image/png;base64," + base64.b64encode(picture.getvalue()).decode()
        result = self.search(mode="image", image=data_url, limit=1)
        self.assertEqual(result["items"][0]["id"], "water")
        self.assertEqual(result["backend"], "颜色与空间布局相似度")
        for payload in [
            dict(mode="combined", text="游泳"),
            dict(mode="text", text=" "),
            dict(mode="image", reference_id="missing"),
            dict(mode="image", image="data:image/png;base64,YWJj"),
            dict(mode="image", image=data_url, reference_id="grass"),
            dict(mode="text", text="狗", limit=-1),
        ]:
            with self.subTest(payload=payload), self.assertRaises(HTTPError) as caught:
                self.search(**payload)
            self.assertEqual(caught.exception.code, 400)
            self.assertTrue(json.load(caught.exception)["error"])

    def test_clip_method_identifies_only_the_active_ranker(self):
        folder = Path(self.temp.name)
        index = folder / "clip.npz"
        vectors = np.eye(3, 512, dtype=np.float32)
        np.savez(index, ids=["grass", "water", "cycle"], vectors=vectors, model=MODEL, revision=REVISION)
        with patch("tutu.retrieval.ClipEncoder") as encoder:
            encoder.return_value.text.return_value = vectors[1]
            texts = {"a dog’s collar, size 3": "contrastive-v2", "狗 on grass": "feedback-v1",
                     "αβγ park": "feedback-v1", "123 🤔": "feedback-v1", "café": "feedback-v1"}
            for override in (None, "feedback-v1", "contrastive-v2"):
                workspace = Workspace(folder / "catalog.json", folder, index, override)
                for words, routed in texts.items():
                    active = override or routed
                    for mode, method in (("text", "文图向量余弦相似度"), ("image", "图像向量余弦相似度"),
                                         ("combined", active)):
                        with self.subTest(override=override, words=words, mode=mode):
                            encoder.return_value.text.reset_mock()
                            result = workspace.search(dict(mode=mode, text=words, reference_id="grass"))
                            self.assertIn(method, result["backend"])
                            if mode != "combined":
                                self.assertNotIn("feedback-v1", result["backend"])
                                self.assertNotIn("contrastive-v2", result["backend"])
                            calls = encoder.return_value.text.call_count
                            if mode == "combined" and active == "contrastive-v2":
                                self.assertGreaterEqual(calls, 2)
                            else:
                                self.assertEqual(calls, 0 if mode == "image" else 1)

    def test_only_listed_files_are_visible(self):
        for url in ["/media/unknown", "/%2e%2e/README.md", "/api/missing"]:
            with self.subTest(url=url), self.assertRaises(HTTPError) as caught:
                urlopen(self.url + url, timeout=5)
            self.assertEqual(caught.exception.code, 404)

    def test_trained_model_routes_english_and_preserves_other_modes(self):
        folder = Path(self.temp.name)
        index = folder / "routing-index.npz"
        vectors = np.eye(3, 512, dtype=np.float32)
        np.savez(index, ids=["grass", "water", "cycle"], vectors=vectors, model=MODEL, revision=REVISION)
        with patch("tutu.retrieval.ClipEncoder") as encoder, patch("tutu.trained_fusion.TrainedFusion.load") as load:
            encoder.return_value.text.return_value = vectors[1]
            load.return_value.scores.return_value = np.array([1., 2., 3.])
            service = Workspace(folder / "catalog.json", folder, index, composition_model=folder / "adapter.npz")
            query = dict(mode="combined", reference_id="grass", text="blue water", limit=2)
            result = service.search(query)
            self.assertIn("trained-fusion", result["backend"])
            self.assertEqual(["cycle", "water"], [row["id"] for row in result["items"]])
            previous = Workspace(folder / "catalog.json", folder, index)
            for mode, text in [("combined", "在水里"), ("text", "blue water"), ("image", "")]:
                payload = dict(query, mode=mode, text=text)
                current, baseline = service.search(payload), previous.search(payload)
                self.assertEqual(current["backend"], baseline["backend"])
                self.assertEqual(current["items"], baseline["items"])
            load.return_value.scores.assert_called_once()
            with self.assertRaises(ValueError):
                Workspace(folder / "catalog.json", folder, composition_model=folder / "adapter.npz")

    def test_catalog_filter_and_pagination(self):
        def browse(params):
            with urlopen(self.url + "/api/catalog?" + params, timeout=5) as response:
                return json.load(response)

        page = browse("offset=1&limit=1")
        self.assertEqual([item["id"] for item in page["items"]], ["water"])
        result = browse("q=CYCLE")
        self.assertEqual(result["items"][0]["id"], "cycle")
        self.assertEqual(result["match_count"], 1)
        self.assertEqual(result["total"], 3)
        self.assertEqual(result["catalog_id"], page["catalog_id"])
        self.assertEqual(browse("category=unknown")["items"], [])
        self.assertEqual(browse("offset=20")["items"], [])
