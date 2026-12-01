"""Small fixtures for the interruptible full-gallery preparation paths."""
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from tools import index_circo_full as indexer
from tools import prepare_circo_full as loader


class FullCacheTest(unittest.TestCase):
    def test_range_resume_repairs_corrupt_data(self):
        etag = "fixture"
        data = b"abcdefgh"

        def response(request, **kwargs):
            self.assertEqual(request.get_header("Range"), "bytes=4-7")
            self.assertEqual(request.get_header("If-match"), '"fixture"')
            out = BytesIO(data[4:])
            out.status = 206
            out.headers = {"Content-Range": "bytes 4-7/8", "ETag": '"fixture"'}
            return out

        with TemporaryDirectory() as temp, patch.multiple(loader, CHUNK=4, SIZE=8, ETAG=etag):
            root = Path(temp)
            archive = root / "partial"
            markers = root / "markers"
            markers.mkdir()
            archive.write_bytes(b"." * 8)
            with patch("urllib.request.urlopen", side_effect=response) as get:
                for _ in range(2):
                    self.assertEqual(loader.get_part(archive, markers, 1), hashlib.md5(data[4:]).hexdigest())
                self.assertEqual(get.call_count, 1)
                archive.write_bytes(b"....efXh")
                loader.get_part(archive, markers, 1)
                self.assertEqual(get.call_count, 2)
            self.assertEqual(archive.read_bytes(), b"....efgh")

    def test_interrupted_or_corrupt_vector_shard_is_replaced(self):
        with TemporaryDirectory() as temp, patch.object(indexer, "ENCODER") as encoder:
            root = Path(temp)
            shard = root / "block.npy"
            photo = root / "one.jpg"
            Image.new("RGB", (8, 8), color="red").save(photo)
            expected = np.eye(1, 512, dtype=np.float32)
            encoder.images.return_value = expected
            shard.write_bytes(b"truncated")
            self.assertEqual(indexer.block(shard, [photo.name], root, False), 1)
            self.assertEqual(indexer.block(shard, [photo.name], root, False), 1)
            encoder.images.assert_called_once()
            np.testing.assert_array_equal(np.load(shard, allow_pickle=False), expected)
