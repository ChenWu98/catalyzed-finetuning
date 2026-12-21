"""Check training math on small CPU tensors."""

import gc
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import torch
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import MANIFEST, RUNS
from grading import math_score
from losses import masked_cross_entropy
from models import load_weights, merge, save_model
from train import RECIPES, backward, batches


class TrainingTests(unittest.TestCase):
    def test_merge(self):
        def w(x):
            return {"a": torch.tensor([x])}

        self.assertEqual(merge(w(4), w(2), w(8), 0.25)["a"].item(), 5.5)
        self.assertEqual(merge(w(4), w(4), w(8), 1.0)["a"].item(), 8.0)
        with self.assertRaises(ValueError):
            merge(w(4), w(2), {}, 0.25)

    def test_loss_and_gradient(self):
        torch.manual_seed(42)
        logits = torch.randn(2, 4, 7, requires_grad=True)
        labels = torch.randint(7, (2, 4))
        mask = labels > 1
        a = masked_cross_entropy(logits, labels, mask, 3)
        b = F.cross_entropy(logits[mask], labels[mask])
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(torch.autograd.grad(a, logits)[0], torch.autograd.grad(b, logits)[0])

    def test_schedule(self):
        files = MANIFEST["files"]
        for task, expected in dict(proof=260, alignment=1249, hard_math=235, science=2810).items():
            batch, epochs, _, _ = RECIPES[task]
            n = files[f"train/{task}.parquet"]["rows"]
            self.assertEqual(len(list(batches(n, batch, epochs, 0, 8))), expected)

    def test_tiny_checkpoint(self):
        cfg = Qwen3Config(
            vocab_size=20,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            tie_word_embeddings=True,
        )
        model = Qwen3ForCausalLM(cfg)
        x = torch.tensor([[1, 2, 3, 4]])
        table = pa.table(dict(input_ids=x.tolist(), first_target=[2]))
        want = F.cross_entropy(model(x).logits[0, 1:3], x[0, 2:])
        self.assertAlmostEqual(backward(model, table, [0], "cpu", 1.0), want.item(), places=5)
        RUNS.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=RUNS) as folder:
            folder = Path(folder)
            cfg.save_pretrained(folder)
            save_model(folder / "test", folder, model.state_dict())
            self.assertNotIn("lm_head.weight", load_weights(folder / "test"))
            other = Qwen3ForCausalLM.from_pretrained(folder / "test")
            with torch.no_grad():
                torch.testing.assert_close(other(x).logits, model(x).logits)
            del other
            gc.collect()
        self.assertEqual(math_score(r"\boxed{5}", "5"), 1.0)
