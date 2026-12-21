"""Train the pretraining or task stage on one node with PyTorch FSDP."""

import argparse
import os
from functools import partial

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from common import DATA, experiment
from losses import masked_cross_entropy
from models import checkpoint, donor, initial, save_model
from torch.distributed.fsdp import (
    FullStateDictConfig,
    MixedPrecision,
    StateDictType,
)
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    AutoModelForCausalLM,
    get_constant_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
    set_seed,
)
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer


# Global task batch, epochs, warmup fraction, random seed.
RECIPES = {
    "proof": (32, 5, 0.10, 20261109),
    "alignment": (32, 1, 0.04, 1),
    "hard_math": (32, 5, 0.10, 1),
    "science": (16, 5, 0.10, 20261107),
}


def batches(n, batch, epochs, rank, world):
    """Match the distributed sampler with seed zero and drop incomplete batches."""
    if batch % world:
        raise ValueError("GPU count must divide the global batch")
    for epoch in range(epochs):
        order = torch.randperm(n, generator=torch.Generator().manual_seed(epoch)).tolist()
        for i in range(0, n - batch + 1, batch):
            yield order[i + rank : i + batch : world]


def backward(model, table, indices, device, weight):
    seqs = [torch.tensor(table["input_ids"][i].as_py(), dtype=torch.long) for i in indices]
    ids = pad_sequence(seqs, batch_first=True).to(device)
    lengths = torch.tensor([len(s) for s in seqs], device=device)
    starts = torch.tensor([table["first_target"][i].as_py() for i in indices], device=device)
    pos = torch.arange(ids.size(1), device=device)
    attention = pos < lengths[:, None]
    targets = (attention & (pos >= starts[:, None]))[:, 1:]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
        logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits[:, :-1]
        loss = masked_cross_entropy(logits, ids[:, 1:], targets)
    (loss * weight).backward()
    return weight * loss.detach().item()


def train(row, stage):
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.cuda.current_device()
    pre = stage == "pretrain"
    task = row["task"]
    batch, epochs, warmup, seed = RECIPES[task]
    if pre:
        batch, epochs = 32, 1
    set_seed(seed)
    source = initial(row) if pre else donor(row)
    path = DATA / "train"
    table = pq.read_table(path / f"{row['method'] if pre else task}.parquet")
    steps = len(table) // batch * epochs
    lr = row["pretrain_lr" if pre else "task_lr"]
    config = dict(attn_implementation="sdpa", trust_remote_code=False)
    net = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.float32, **config)
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy = partial(transformer_auto_wrap_policy, transformer_layer_cls={Qwen3DecoderLayer})
    mp = MixedPrecision(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.float32
    )
    model = FSDP(
        net, device_id=device, auto_wrap_policy=policy, mixed_precision=mp, sync_module_states=True
    ).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    schedule = (
        get_constant_schedule_with_warmup(opt, 45)
        if pre
        else get_cosine_schedule_with_warmup(opt, int(warmup * steps), steps)
    )
    for step, indices in enumerate(batches(len(table), batch, epochs, rank, world)):
        opt.zero_grad(set_to_none=True)
        micro = 4 if task == "alignment" and not pre else 1
        if len(indices) % micro:
            raise ValueError("Use eight GPUs or a divisor of eight")
        loss = 0.0
        for i in range(0, len(indices), micro):
            loss += backward(model, table, indices[i : i + micro], device, micro / len(indices))
        norm = model.clip_grad_norm_(1.0)
        if not torch.isfinite(norm):
            raise FloatingPointError(f"Nonfinite gradient at step {step}")
        opt.step()
        schedule.step()
        if step % 10 == 0 or step + 1 == steps:
            avg = torch.tensor(loss / world, device=device)
            dist.all_reduce(avg)
            if rank == 0:
                print(f"{stage} {step + 1}/{steps} loss={avg.item():.6f}", flush=True)
    state_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, state_cfg):
        state = model.state_dict()
    if rank == 0:
        save_model(checkpoint(row, stage), source, state)
    dist.barrier()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("id", type=int)
    ap.add_argument("stage", choices=["pretrain", "task"])
    args = ap.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        train(experiment(args.id), args.stage)
    finally:
        dist.destroy_process_group()
