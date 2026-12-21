"""Train and evaluate one model, or reproduce a paper sweep."""

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from common import ROOT, RUNS, TASKS, prepare, read_grid, read_json
from evaluate import attempts, directory, grade, parallel_generate
from models import checkpoint, deploy


# Task learning rate and merge scale for a single run.
DEFAULTS = {
    "proof": (3e-5, 0.75),
    "alignment": (1e-5, 0.25),
    "hard_math": (5e-5, 0.5),
    "science": (5e-5, 0.5),
}


def select(grid, task, method=None, *, sweep=False, task_lr=None, scale=None):
    if sweep:
        if task_lr is not None or scale is not None:
            raise ValueError("Use --task-lr and --scale only for a single model")
        return [
            r for r in grid if (not task or r["task"] == task) and (not method or r["method"] == method)
        ]

    method = method or "fineweb"
    if method == "reference":
        if task_lr is not None or scale is not None:
            raise ValueError("The original model has no task learning rate or merge scale")
    else:
        default_lr, default_scale = DEFAULTS[task]
        task_lr = default_lr if task_lr is None else task_lr
        scale = default_scale if scale is None else scale
    rows = [
        r
        for r in grid
        if (r["task"], r["method"], r["task_lr"], r["scale"]) == (task, method, task_lr, scale)
    ]
    if len(rows) != 1:
        raise ValueError(f"No unique {task} run for {method} with task LR {task_lr} and scale {scale}")
    return rows


def describe(row):
    method = {"fineweb": "Catalyzed Finetuning (FineWeb-Edu)", "dclm": "Catalyzed Finetuning (DCLM)"}
    parts = [row["task"], method.get(row["method"], row["method"])]
    if row["pretrain_lr"]:
        parts.append(f"pretraining LR {row['pretrain_lr']:g}")
    if row["task_lr"]:
        parts.extend([f"task LR {row['task_lr']:g}", f"merge scale {row['scale']:g}"])
    return " | ".join(parts)


def plan(rows):
    if len(rows) == 1:
        print(describe(rows[0]))
    for stage in ("pretrain", "task"):
        paths = {checkpoint(r, stage) for r in rows} - {None}
        print(f"{stage} runs: {len(paths)}, cached: {sum(p.exists() for p in paths)}")
    print(f"Evaluations: {len(rows)}")
    calls = sum(attempts(r["task"]) * {"proof": 60, "alignment": 200}.get(r["task"], 0) for r in rows)
    if calls:
        print(f"Up to {calls:,} OpenAI API calls for grading.")
    return calls


def train(row, gpus):
    for stage in ("pretrain", "task"):
        path = checkpoint(row, stage)
        if path and not (path / "model.safetensors").is_file():
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc_per_node={gpus}",
                    str(ROOT / "scripts/train.py"),
                    str(row["id"]),
                    stage,
                ],
                check=True,
            )


def execute(row, gpus, use_judge):
    scores = directory(row) / "scores.json"
    if scores.exists():
        return read_json(scores)
    train(row, gpus)
    with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
        model = deploy(row, Path(tmp) / "merged")
        parallel_generate(row, model, gpus)
    return grade(row, use_judge)


def collect(grid):
    # Include only actual reruns. Never fill missing results from the paper.
    path = RUNS / "rerun.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(grid[0]))
        writer.writeheader()
        for r in grid:
            scores = directory(r) / "scores.json"
            if scores.is_file():
                actual = read_json(scores)
                writer.writerow(
                    dict(
                        r,
                        task_attempts=attempts(r["task"]),
                        aime_attempts=attempts("aime"),
                        task_score=actual["task_score"],
                        aime_score=actual["aime_score"],
                    )
                )


def main():
    grid = read_grid()
    parser = argparse.ArgumentParser(description=__doc__)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--task", choices=TASKS, help="Run one model on this task")
    which.add_argument("--all", action="store_true", help="Run the full sweep across all tasks")
    parser.add_argument(
        "--method",
        choices=sorted({r["method"] for r in grid}),
        help="Defaults to fineweb for one run and all methods for a sweep",
    )
    parser.add_argument("--task-lr", type=float, help="Task learning rate from the paper sweep")
    parser.add_argument("--scale", type=float, choices=[0.25, 0.5, 0.75, 1.0], help="Merge scale")
    parser.add_argument("--sweep", action="store_true", help="Run all rates and scales for the task")
    parser.add_argument("--gpus", type=int, default=8, choices=[1, 2, 4, 8])
    parser.add_argument("--execute", action="store_true", help="Train and evaluate")
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Grade visible answers with the paid OpenAI API",
    )
    args = parser.parse_args()
    try:
        rows = select(
            grid,
            args.task,
            args.method,
            sweep=args.sweep or args.all,
            task_lr=args.task_lr,
            scale=args.scale,
        )
    except ValueError as error:
        parser.error(str(error))
    calls = plan(rows)
    if not args.execute:
        print("Add --execute to run.")
        return
    if calls and not (args.judge and os.getenv("OPENAI_API_KEY")):
        parser.error("Proof and alignment require --judge and OPENAI_API_KEY")
    RUNS.mkdir(parents=True, exist_ok=True)
    prepare(rows)
    for row in rows:
        scores = execute(row, args.gpus, args.judge)
        print(describe(row), scores, flush=True)
        collect(grid)


if __name__ == "__main__":
    main()
