import csv
import unittest

import torch

from dataset.select import screen
from dataset.data import batches
from guide.csp import targets
from guide.masking import mask
from tokenizer.kmer import CULL, IDS, MASK, PAD, encode, remove
from run import run


class MethodTests(unittest.TestCase):
    def test_rules(self):
        with open("examples/scores.csv") as f:
            rows = list(csv.DictReader(f))
        results = list(screen(rows))
        self.assertEqual([r[-1] for r in results], ["", "stable", "benefit", "scaling"])
        self.assertEqual(results[0][-2], "keep")
        rows[0]["baseline"] = ""
        self.assertEqual(next(screen(rows))[-2], "unknown")

    def test_targets(self):
        x = torch.tensor([encode("ACGTC")])
        visible, labels = mask(x, torch.tensor([[False, True, False, False]]))
        self.assertEqual(visible.tolist()[0], [MASK, MASK, MASK, IDS["TC"]])
        self.assertEqual(labels.tolist()[0], [-100, IDS["CG"], -100, -100])
        self.assertEqual(targets(visible).tolist()[0], [-100, -100, -100, IDS["GA"]])

    def test_edges(self):
        x = torch.tensor([[PAD, 1, 2, 3, 4, PAD]])
        v, _ = mask(x, torch.tensor([[False, True, False, False, True, False]]))
        self.assertEqual(v.tolist()[0], [PAD, MASK, MASK, MASK, MASK, PAD])
        self.assertTrue((targets(v) == -100).all())

    def test_removal(self):
        x = torch.tensor(encode("ACGTAC"))
        self.assertEqual(remove(x, "AC").tolist(), [CULL, *encode("CGTA"), CULL])

    def test_split(self):
        x, positions = batches(7)
        self.assertEqual(len(x.unique(dim=0)), 160)
        self.assertTrue((positions.sum(1) == 1).all())

    def test_controls(self):
        a, b, c = list(run(steps=2))
        self.assertEqual(a["csp_loss"], "")
        self.assertGreater(b["csp_loss"], 0)
        self.assertGreater(c["hits"], 0)
        self.assertEqual(a["targets"], b["targets"])
        self.assertEqual(b["targets"], c["targets"])
        self.assertEqual([a, b, c], list(run(steps=2)))
