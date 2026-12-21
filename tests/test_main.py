"""Check the experiment grid and grading rules."""

import json
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import MANIFEST, RUNS, TASKS, needed, read_grid
from evaluate import CLOSE, STAGE_ONE, continue_proof, directory, requests_for
from grading import choice_answer, proof_grade, score, visible_answer
from models import checkpoint
from run import select


class MainTests(unittest.TestCase):
    def test_proof_example(self):
        (row,) = select(read_grid(), "proof")
        self.assertEqual((row["method"], row["pretrain_lr"]), ("fineweb", 1e-7))
        self.assertEqual((row["task_lr"], row["scale"]), (3e-5, 0.75))
        self.assertEqual(
            set(needed(row)), {"train/fineweb.parquet", "train/proof.parquet", "eval/proof.json"}
        )

    def test_single_runs(self):
        grid = read_grid()
        for task in TASKS:
            (row,) = select(grid, task)
            self.assertEqual((row["task"], row["method"]), (task, "fineweb"))
        for row in grid:
            selected = select(
                grid, row["task"], row["method"], task_lr=row["task_lr"], scale=row["scale"]
            )
            self.assertEqual(selected, [row])
        with self.assertRaises(ValueError):
            select(grid, "proof", task_lr=0)

    def test_sweep(self):
        rows = read_grid()
        self.assertEqual(select(rows, None, sweep=True), rows)
        self.assertEqual(len(select(rows, "proof", sweep=True)), 33)
        self.assertEqual(len(select(rows, "proof", "dclm", sweep=True)), 8)
        self.assertEqual([r["id"] for r in rows], list(range(180)))
        self.assertEqual({p for r in rows for p in needed(r)}, set(MANIFEST["files"]))
        self.assertEqual(len({checkpoint(r, "pretrain") for r in rows} - {None}), 6)
        scales = defaultdict(list)
        for r in rows:
            if r["method"] != "reference":
                scales[checkpoint(r, "task")].append(r["scale"])
        self.assertEqual(len(scales), 44)
        for s in scales.values():
            self.assertEqual(sorted(s), [0.25, 0.5, 0.75, 1.0])

    def test_task_scores(self):
        for task in TASKS:
            rows = [r for r in read_grid() if r["task"] == task]
            (ref,) = [r for r in rows if r["method"] == "reference"]
            rates = 2 if task == "proof" else 3
            self.assertEqual(
                Counter(r["method"] for r in rows),
                dict(
                    sft=4 * rates,
                    grafting=4 * rates,
                    dclm=4 * rates,
                    fineweb=4 * rates,
                    reference=1,
                ),
            )
            self.assertIsNone(ref["scale"])
            for row in rows:
                for field in ("aime_score", "task_score"):
                    self.assertTrue(0 <= row[field] <= 100, (row["id"], field))

    def test_evaluation_seeds(self):
        seeds = list(range(16, 0, -1))
        for task in TASKS:
            examples = [dict(dataset=name, seeds=seeds) for name in (task, "aime")]
            jobs = list(requests_for(dict(examples=examples)))
            count = 3 if task in ("proof", "alignment") else 8
            self.assertEqual([s for _, s in jobs], seeds[:count] + seeds[:8])
        with self.assertRaises(ValueError):
            list(requests_for(dict(examples=[dict(dataset="hard_math", seeds=seeds[:7])])))

    def test_rerun_cache(self):
        for row in read_grid():
            previous = RUNS / "eval" / str(row["id"])
            changed = row["task_attempts"] == 16 or row["aime_attempts"] == 16
            self.assertEqual(directory(row) != previous, changed)

    def test_proof_budget(self):
        self.assertIsNone(continue_proof([1, 2], "stop"))
        tokens = [1] * STAGE_ONE
        ids, remaining = continue_proof(tokens, "length")
        self.assertEqual(ids[-3:], CLOSE)
        self.assertEqual(len(ids) + remaining, 49152)
        tokens[-1] = 151668
        self.assertEqual(continue_proof(tokens, "length"), (tokens, 49152 - STAGE_ONE))

    def test_alignment(self):
        prompt = dict(question="q", dataset="alignment")
        values = {f"q{i}": i % 2 for i in range(1, 7)}
        inputs = dict(system="system", rubric=values)
        with patch("grading.judge", return_value=json.dumps(dict(values, evidence="x"))) as mocked:
            self.assertEqual(score(prompt, "", inputs, True), 0)
            mocked.assert_not_called()
            self.assertEqual(score(prompt, "answer", inputs, True), 0.5)
            mocked.assert_called_once()

    def test_grading(self):
        self.assertEqual(visible_answer("thinking"), "")
        self.assertEqual(visible_answer("thinking</think> answer"), "answer")
        self.assertEqual(choice_answer(r"\boxed{A}</think>\boxed{\text{B}}"), "B")
        with self.assertRaises(ValueError):
            proof_grade("No grade")
        item = dict(dataset="proof", problem="q", solution="s", grading_guidelines="g")
        with patch("grading.judge", return_value="<points>4 out of 7</points>") as judge:
            with self.assertRaises(ValueError):
                score(item, "p", {})
            judge.assert_not_called()
            self.assertAlmostEqual(score(item, "p", {}, True), 4 / 7)
            with self.assertRaises(ValueError):
                score(item, "<think>scratch</think>p", {}, True)
            judge.assert_called_once()
