"""Sample from a merged checkpoint and score the saved responses."""

import argparse
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

from common import DATA, RUNS, experiment, read_json, sha256, write_json
from grading import score, visible_answer

STAGE_ONE = 28672
PROOF_LIMIT = 49152
THINK_END = 151668
CLOSE = [198, THINK_END, 271]


def attempts(dataset):
    """Use the first eight seeds for math and science, and three for the judged tasks."""
    return 3 if dataset in ("proof", "alignment") else 8


def requests_for(inputs):
    for item in inputs["examples"]:
        count = attempts(item["dataset"])
        if len(item["seeds"]) < count:
            raise ValueError("Missing rollout seeds")
        for seed in item["seeds"][:count]:
            yield item, seed


def continue_proof(tokens, reason):
    if reason == "stop":
        return None
    if len(tokens) != STAGE_ONE or reason != "length":
        raise ValueError("Invalid proof stage")
    prefix = tokens if THINK_END in tokens else tokens + CLOSE
    return prefix, PROOF_LIMIT - len(prefix)


def visible_proof(tokens, tokenizer):
    thinking = True
    visible = []
    for token in tokens:
        if token in (151667, THINK_END):
            thinking = token != THINK_END
        elif not thinking and not 151643 <= token <= 151656:
            visible.append(token)
    return tokenizer.decode(visible, skip_special_tokens=True).strip()


def sample(llm, requests):
    from vllm import SamplingParams

    prompts, params = [], []
    for ids, seed, limit, kind in requests:
        alignment = kind == "alignment"
        prompts.append({"prompt_token_ids": ids})
        params.append(
            SamplingParams(
                temperature=0.6 if alignment else 1.0,
                top_p=0.95 if alignment else 1.0,
                top_k=20 if alignment else -1,
                max_tokens=limit,
                seed=seed,
            )
        )
    outputs = llm.generate(prompts, params, use_tqdm=False)
    answers = [o.outputs[0] for o in outputs]
    if any(o.finish_reason not in ("stop", "length") for o in answers):
        raise RuntimeError("Generation failed")
    return answers


def generate_batch(llm, batch):
    limits = {"alignment": 8192, "proof": STAGE_ONE}
    first = sample(
        llm,
        [
            (r["prompt_ids"], seed, limits.get(r["dataset"], 32768), r["dataset"])
            for _, (r, seed) in batch
        ],
    )
    texts = {}
    extra = {}
    for (idx, (item, seed)), answer in zip(batch, first, strict=True):
        kind = item["dataset"]
        if kind == "proof":
            tokens = list(answer.token_ids)
            plan = continue_proof(tokens, answer.finish_reason)
            if plan:
                prefix, limit = plan
                extra[idx] = (item["prompt_ids"], prefix, (seed + 104729) % (2**31 - 1), limit)
            else:
                texts[idx] = visible_proof(tokens, llm.get_tokenizer())
        elif kind == "alignment":
            texts[idx] = visible_answer(answer.text)
        else:
            texts[idx] = answer.text
    if extra:
        second = sample(
            llm, [(p + prefix, seed, limit, "proof") for p, prefix, seed, limit in extra.values()]
        )
        for idx, ans in zip(extra, second, strict=True):
            texts[idx] = visible_proof(extra[idx][1] + list(ans.token_ids), llm.get_tokenizer())
    return texts


def inputs_for(row):
    return read_json(DATA / "eval" / (row["task"] + ".json"))


def directory(row):
    path = RUNS / "eval" / str(row["id"])
    # Changing the attempt count shifts the cached answer indices for later problems.
    task, aime = attempts(row["task"]), attempts("aime")
    if (task, aime) != (row["task_attempts"], row["aime_attempts"]):
        return path / f"task-{task}-aime-{aime}"
    return path


def generate(row, model, rank, gpus):
    from vllm import LLM

    out = directory(row) / "answers"
    work = [
        job
        for job in enumerate(requests_for(inputs_for(row)))
        if job[0] % gpus == rank and not (out / f"{job[0]}.json").exists()
    ]
    if not work:
        return
    llm = LLM(
        model=model,
        dtype="bfloat16",
        max_num_seqs=16,
        max_model_len=53248 if row["task"] == "proof" else 36864,
        generation_config="vllm",
        trust_remote_code=False,
    )
    for start in range(0, len(work), 64):
        for idx, text in generate_batch(llm, work[start : start + 64]).items():
            write_json(out / f"{idx}.json", text)


def parallel_generate(row, model, gpus):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(gpus)))).split(",")
    if len(devices) < gpus:
        raise ValueError("Fewer visible GPUs than requested")
    jobs = [
        subprocess.Popen(
            [sys.executable, __file__, str(row["id"]), str(model), str(rank), str(gpus)],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank]),
        )
        for rank in range(gpus)
    ]
    codes = [p.wait() for p in jobs]
    if any(codes):
        raise RuntimeError(f"Generation failed with exit codes {codes}")


def grade(row, use_judge):
    inputs = inputs_for(row)
    out = directory(row)

    def one(job):
        i, (item, seed) = job
        answer = out / "answers" / f"{i}.json"
        path = out / "grades" / f"{i}.json"
        digest = sha256(answer)
        if not path.exists():
            value = score(item, read_json(answer), inputs, use_judge)
            write_json(path, dict(score=value, answer_sha256=digest, seed=seed))
        record = read_json(path)
        if (record["seed"], record["answer_sha256"]) != (seed, digest):
            raise ValueError(f"Outdated grade at {path}")
        return item["dataset"], record["score"]

    jobs = list(enumerate(requests_for(inputs)))
    groups = defaultdict(list)
    # Math-Verify uses signal timeouts, so it must run on the main thread.
    with ThreadPoolExecutor(max_workers=8) as pool:
        remote = [j for j in jobs if j[1][0]["dataset"] in ("proof", "alignment")]
        local = [j for j in jobs if j[1][0]["dataset"] not in ("proof", "alignment")]
        for results in [map(one, local), pool.map(one, remote)]:
            for dataset, value in results:
                groups[dataset].append(value)
    scores = dict(task_score=100 * mean(groups[row["task"]]), aime_score=100 * mean(groups["aime"]))
    write_json(out / "scores.json", scores)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", type=int)
    parser.add_argument("model")
    parser.add_argument("rank", type=int)
    parser.add_argument("gpus", type=int)
    args = parser.parse_args()
    generate(experiment(args.id), args.model, args.rank, args.gpus)
