"""Resolve the two initial checkpoints and transfer the task update."""

import shutil
import tempfile
from pathlib import Path

from common import RUNS, read_json

# Each pair gives the post-trained model and the released base model.
MODELS = {
    "4b": [
        ("Qwen/Qwen3-4B-Thinking-2507", "768f209d9ea81521153ed38c47d515654e938aea"),
        ("Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539"),
    ],
    "1.7b": [
        ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
        ("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"),
    ],
}
ASSETS = [
    "config.json",
    "generation_config.json",
    "tokenizer*.json",
    "*.jinja",
    "special_tokens_map.json",
    "added_tokens.json",
    "merges.txt",
    "vocab.json",
]


def size(task):
    return "4b" if task in ("proof", "alignment") else "1.7b"


def initial(row, base=False):
    from huggingface_hub import snapshot_download

    repo, rev = MODELS[size(row["task"])][int(base)]
    return Path(
        snapshot_download(
            repo, revision=rev, allow_patterns=ASSETS + ["*.safetensors", "*.safetensors.index.json"]
        )
    )


def checkpoint(row, stage):
    """Share training across scales, and identical pretraining across tasks."""
    if stage == "pretrain":
        if not row["pretrain_lr"]:
            return None
        key = (size(row["task"]), row["method"], row["pretrain_lr"])
    else:
        if row["method"] == "reference":
            return None
        key = tuple(row[k] for k in ("task", "method", "pretrain_lr", "task_lr"))
    return RUNS / "models" / "-".join(str(v) for v in key if v is not None)


def donor(row):
    return checkpoint(row, "pretrain") or initial(row, base=row["method"] == "grafting")


def save_model(path, source, weights):
    """Keep the architecture and tokenizer of the model receiving the update."""
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        for pattern in ASSETS:
            for f in source.glob(pattern):
                shutil.copyfile(f, Path(folder) / f.name)
        if read_json(source / "config.json").get("tie_word_embeddings"):
            weights.pop("lm_head.weight", None)
        save_file(weights, str(Path(folder) / "model.safetensors"), metadata={"format": "pt"})
        Path(folder).rename(path)


def load_weights(path):
    from safetensors.torch import load_file

    index = path / "model.safetensors.index.json"
    files = set(read_json(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    weights = {}
    for name in files:
        weights.update(load_file(str(path / name)))
    if read_json(path / "config.json").get("tie_word_embeddings"):
        weights.pop("lm_head.weight", None)
    return weights


# Adapted the SDPO merge to work with in-memory weight dictionaries.
def merge(post, start, end, scale):
    """Add the scaled task update. Accumulate in FP32 and export in BF16."""
    import torch

    if not post.keys() == start.keys() == end.keys():
        raise ValueError("Mismatched checkpoint keys")
    out = {}
    for name, p in post.items():
        if not p.shape == start[name].shape == end[name].shape:
            raise ValueError(f"Mismatched tensor shape for {name}")
        v = p.float() + scale * (end[name].float() - start[name].float())
        if not torch.isfinite(v).all():
            raise ValueError(f"Nonfinite tensor {name}")
        out[name] = v.bfloat16()
    return out


def deploy(row, output):
    post = initial(row)
    if row["method"] == "reference":
        return post
    weights = merge(
        load_weights(post), load_weights(donor(row)), load_weights(checkpoint(row, "task")), row["scale"]
    )
    save_model(output, post, weights)
    return output
