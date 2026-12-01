import unittest

import numpy as np

from tutu.demo_search import DemoSearch, split_requirements


class DemoSearchTests(unittest.TestCase):
    def setUp(self):
        # Deliberately independent of the shipped catalogue and of image colour.
        self.engine = DemoSearch([
            {"title": "城市桥上的行人", "tags": ["桥梁", "行人", "市区"]},
            {"title": "雾中的石桥", "tags": ["桥梁", "薄雾", "石头"]},
            {"title": "雾中的行人", "tags": ["人物", "薄雾"]},
            {"title": "静静的石桥", "tags": ["桥梁", "石头", "无人"]},
        ])

    def test_polarity_inside_modifier(self):
        scores = self.engine.scores("没有人的城市大桥", "text", None, None)
        self.assertLess(scores[0], scores[3])
        scores = self.engine.scores("没人的桥，想要薄雾", "text", None, None)
        self.assertEqual(np.argmax(scores), 1)

    def test_substitution_and_list_exclusion(self):
        positive, excluded = split_requirements("把晴天换成大雾，不要人和车")
        self.assertIn("大雾", positive)
        self.assertNotIn("晴天", positive)
        self.assertEqual(excluded, ["晴天", "人", "车"])

    def test_relative_edit_keeps_subject(self):
        scores = self.engine.scores("希望有薄雾", "combined", 0, np.ones(4))
        self.assertGreater(scores[1], scores[2])

    def test_evidence_for_unlisted_terms(self):
        # A term can be learnt from metadata without being in the synonym table.
        scores = self.engine.scores("石头", "text", None, None)
        self.assertGreater(scores[1], scores[0])
        self.assertIsNone(self.engine.scores("xzqz", "text", None, None))
