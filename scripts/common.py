"""Experiment settings and data files."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUNS = ROOT / "outputs"
GRID = ROOT / "results/main.csv"
TASKS = ("proof", "alignment", "hard_math", "science")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def read_grid():
    with GRID.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in row.keys() - {"task", "method"}:
            cast = int if key in ("id", "task_attempts", "aime_attempts") else float
            row[key] = cast(row[key]) if row[key] else None
    return rows


def experiment(index):
    row = read_grid()[index]
    if row["id"] != index:
        raise ValueError(f"Unknown experiment {index}")
    return row


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


MANIFEST = read_json(ROOT / "manifests/data.json")


def needed(row):
    task, method = row["task"], row["method"]
    yield f"eval/{task}.json"
    if method != "reference":
        yield f"train/{task}.parquet"
    if row["pretrain_lr"]:
        yield f"train/{method}.parquet"


def prepare(rows):
    for name in sorted({name for row in rows for name in needed(row)}):
        spec = MANIFEST["files"][name]
        path = DATA / name
        if not path.exists():
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                MANIFEST["repo"], name, repo_type="dataset", revision=MANIFEST["revision"], local_dir=DATA
            )
        if path.stat().st_size != spec["bytes"] or sha256(path) != spec["sha256"]:
            raise ValueError(f"Checksum mismatch for {path}")
