import importlib.util
import unittest

import numpy as np

from tutu.clip import ClipEncoder, FILES, model_dir
from tutu.multilingual import installed_model


class ChineseClipTest(unittest.TestCase):
    @unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("onnxruntime", "safetensors", "tokenizers"))
                         and installed_model() and all((model_dir() / name).is_file() for name in FILES),
                         "可选的 CLIP 模型尚未安装")
    def test_routes_chinese_and_preserves_image_embedding_space(self):
        encoder = ClipEncoder()
        english = encoder.text("a dog swimming in the water")
        self.assertIsNone(encoder.chinese_encoder)
        chinese = encoder.text("在水中游泳的狗")
        self.assertIsNotNone(encoder.chinese_encoder)
        self.assertEqual(chinese.shape, (512,))
        self.assertAlmostEqual(float(np.linalg.norm(chinese)), 1.0, places=5)
        self.assertGreater(float(chinese @ english), float(chinese @ encoder.text("a parked bicycle")))
        np.testing.assert_array_equal(encoder.text("a dog swimming in the water"), english)
