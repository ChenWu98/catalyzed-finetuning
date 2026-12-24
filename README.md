# Catalyzed Finetuning

Reference implementation for the paper<br>
**Catalyzed Finetuning: Simulating Pretrained Models Improves Continual Learning for Post-Trained Models**<br>
Chen Henry Wu, Arnav Chavan, Aditi Raghunathan<br>
Preprint 2026

[Project page](https://ar-forum.github.io/catalyzed-finetuning-web/)

## Setup

Use Python 3.12 and CUDA. Sign in to Hugging Face with access to the [prepared training and evaluation data](https://huggingface.co/datasets/ChenWu98/catalyzed-finetuning).

```bash
python -m pip install -r requirements.txt
hf auth login
```

## Train and evaluate on proof generation

Set `OPENAI_API_KEY` for proof grading. OpenAI API charges apply. Omit `--execute` to preview the run.

```bash
python scripts/run.py --task proof --judge --execute
```

The script runs Catalyzed Finetuning on eight GPUs.

1. It finetunes a copy of Qwen3-4B-Thinking-2507 on 300M FineWeb-Edu tokens at `1e-7`.
2. It finetunes that copy on 1,682 FineProofs-SFT examples for five epochs at `3e-5`.
3. It adds 75% of the weight change from step 2 to the original model.

The script evaluates the merged model on both benchmarks. `gpt-6.1-sol` grades each visible proof independently.

| Benchmark | Attempts per problem | Score |
|---|---:|---|
| IMO-ProofBench | 3 | Mean grade out of 7, rescaled to 0–100 |
| AIME 2025 | 8 | Accuracy (%) |

Compare `outputs/rerun.csv` with the [paper scores](results/main.csv). The script saves both training checkpoints in `outputs/models/`. Use [`deploy()`](scripts/models.py#L110) to export the merged model.

## Other experiments

Use `--method dclm` to switch to DCLM. Use `--method fineweb --sweep` to try all proof learning rates and merge scales with FineWeb-Edu.

For `--task alignment`, keep `--judge`. For `--task science` or `--task hard_math`, omit it. These tasks use automatic answer checks.

## License

[Apache 2.0](LICENSE)
