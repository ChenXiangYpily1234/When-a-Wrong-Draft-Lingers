# Markov-Consistent Policy Optimization

Training, inference and evaluation for *When a Wrong Draft Lingers*. This package contains the MPO implementation, the five primary comparison methods, the RISE extension and the controlled variants. It also contains an offline replay of the main results. Read [the provenance note](docs/AUDIT.md) before quoting the historical 4B results.

## Choose an entry point

| Task | Command or module |
|---|---|
| Check distribution integrity | `python verify.py` |
| Inspect the main recipe without loading PyTorch | `python train.py --family qwen3 --method MPO --describe` |
| Recalculate Table 1 from per-question counts | `python replay_table.py` |
| Prepare the ordered DAPO pool | `data/prepare_train.py` |
| Prepare the five additional evaluation sets | `data/prepare_public.py` |
| Train or resume any policy | `train.py` |
| Generate with a base model or any saved policy | `infer.py` |
| Grade and check complete evaluation grids | `score.py` |
| Compare aligned per-question scores | `compare.py` |

[Method details](docs/METHODS.md) describe the objectives, defaults, historical differences and configurable assumptions. [Verification](docs/VALIDATION.md) describes the tests and their limits.

## Environment

Run commands from the extracted `MPO` directory. Use Python 3.11 on Linux. The companion benchmark can be extracted alongside this directory as `../OOD-History-Triplet`. A working CUDA installation and substantial GPU memory are needed for the large models. The small integration test runs on CPU.

```bash
python verify.py
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python replay_table.py --paired
python -m unittest discover -s tests -v
```

The statistical replay needs only NumPy. For vLLM, install `requirements-vllm.txt` using the appropriate CUDA wheels. FlashAttention 2 is optional. The original GPU configuration used `flash-attn 2.8.3`. The training command defaults to SDPA. For separate sampling and training environments use `--rollout-python` to point at an interpreter with the vLLM requirements.

## CPU end-to-end check

This exercise creates a tiny random Qwen3 model, tokenizer and synthetic examples, performs two optimizer updates, saves the adapter, loads it for inference and evaluates six generated responses. It requires no downloads after installation. Numerical scores in this example have no scientific meaning.

```bash
python tests/tiny_fixture.py demo
python train.py --family qwen3 --method MPO --model demo/model \
  --data demo/train.jsonl --out demo/run --device cpu \
  --allow-custom-data --allow-custom-model --max-collections 1 \
  --groups 2 --update-groups 1 --cap 6
python infer.py --family qwen3 --model demo/model --backend hf --device cpu \
  --adapter demo/run/step-00001 --data demo/triplets.json --allow-custom-data \
  --draws 1 --max-tokens 5 --output demo/predictions.jsonl
python score.py --data demo/triplets.json --allow-custom-data --draws 1 \
  --out demo/results demo/predictions.jsonl
```

Use a new directory when repeating an experiment. Training and inference refuse existing output paths.

## Prepare real data and models

Obtain the DAPO-Math-17k training parquet containing `prompt` and `reward_model`. The input file used by the original preparation had SHA-256 `039f3afd689c846985bd2bf58e55a2210a8b08a1a9e1f60dbc07107a5f341925`. The published ID list captures the exact order after deduplication, exclusion of held-out matches, removal of conflicting answers and seed-42 shuffling.

```bash
python data/prepare_train.py ./sources/dapo-math-17k.parquet
```

The builder checks all 16,542 IDs and the complete UTF-8 JSONL digest `9f86d51d0dd1960327e3bcd519609d55b04783d26b9fdab88c6dd9acb904fc56`. Custom data require `--allow-custom-data` and one JSON object per line with unique `id`, string `problem` and `truth` fields.

Use local Hugging Face format checkpoints with safetensors. The paths below are examples.

| Family | Backbone | Main MPO endpoint |
|---|---|---|
| `qwen3` | `Qwen/Qwen3-4B-Base` | 101 collections in the reference run |
| `qwen25` | `Qwen/Qwen2.5-7B-Instruct` | 101 collections in the reference run |
| `phi4` | `microsoft/Phi-4-mini-instruct` | 87 collections, fixed rollout budget |

## Train

The command below uses eight synchronized replicas with one colocated rollout worker on each GPU. Start it on a free node. The configured vLLM footprint must leave memory for training, gradients and the immutable base weights used during policy synchronization.

```bash
export BASE_MODEL=./models/Qwen3-4B-Base
torchrun --standalone --nproc_per_node=8 train.py \
  --family qwen3 --method MPO --model "$BASE_MODEL" --out outputs/mpo \
  --device cuda --backend vllm --attention flash_attention_2 --seed 42
```

To train a comparison policy, choose one of `GRPO`, `DAPO`, `MRT`, `VinePPO` or `SCoRe` and a new directory. For example,

```bash
torchrun --standalone --nproc_per_node=8 train.py \
  --family qwen3 --method GRPO --model "$BASE_MODEL" --out outputs/grpo \
  --device cuda --backend vllm --attention flash_attention_2 --seed 42
```

Use `python train.py` and `--backend hf` to sample directly from the live PEFT model on a single device. Check `python train.py --help` for overrides. Use `--protocol equal` to finish at the generated-question budget, `--protocol coverage` for the extended Phi run, and `--protocol matched` for clipped, strictly RL-only clean re-entry in matched controls.

The trainer writes `run.json`, `updates.jsonl`, checkpoint directories and `summary.json`. Each checkpoint contains the PEFT adapter, optimizer, RNG states, stream position, FIFO, any pending DAPO groups, and integrity checks. The final directory name is recorded in `summary.json`. A fixed rollout budget and the end of the original question stream can yield different endpoints.

To continue after an interruption, repeat the previous command with a fresh `--out` directory and add `--resume outputs/mpo/step-00080`, substituting the last complete step. The model, data, recipe and rank count must agree. `--max-collections` is an absolute stop. Only resume trusted local optimizer states.

## Inference and grading

The base model is evaluated by omitting `--adapter`. All policies use the same family-specific evaluation template. The companion benchmark supplies `triplets.json`. No training state or sampler is required for evaluation.

```bash
export TRIPLETS=../OOD-History-Triplet/triplets.json
python infer.py --family qwen3 --model "$BASE_MODEL" --data "$TRIPLETS" \
  --adapter outputs/mpo/step-00101 --output mpo.jsonl
python infer.py --family qwen3 --model "$BASE_MODEL" --data "$TRIPLETS" \
  --adapter outputs/grpo/step-00088 --output grpo.jsonl
python score.py --data "$TRIPLETS" --workers 8 --out mpo_scores mpo.jsonl
python score.py --data "$TRIPLETS" --workers 8 --out grpo_scores grpo.jsonl
python compare.py grpo_scores/scores.npz mpo_scores/scores.npz
```

Use `--world 8 --rank 0` through `--rank 7` for independent, disjoint question shards, each with its own output. Pass all shard files to the same scoring invocation. The reference triplet protocol needs 39,600 completions per policy. For a fast check, add `--limit 2 --draws 1 --max-tokens 64` to inference and `--limit 2 --draws 1` to scoring. The label-free prompt exporter uses `--backend prompts`. See the benchmark README for the full metrics and score format.

### Public single-turn evaluation

Provide the following source files locally. The builder reconstructs and checks the historical order and hash.

- `sources/bench/{MATH-500,AIME24,AIME25}/test.parquet` in the prompt and reward-model schema.
- `sources/external/minerva.parquet` from `knoveleng/Minerva-Math` and `olympiad.parquet` from OlympiadBench `OE_TO_maths_en_COMP`.
- `sources/external/gpqa_diamond.csv` with the original GPQA option columns. Use the source under its access conditions.

```bash
python data/prepare_public.py --train data/train.jsonl --bench sources/bench \
  --data sources/external --out data/public.json
python infer.py --family qwen3 --model "$BASE_MODEL" --adapter outputs/mpo/step-00101 \
  --panel public --data data/public.json --output public.jsonl
python score.py --panel public --data data/public.json --workers 8 \
  --out public_scores public.jsonl
```

All five sets give 1,699 questions and 27,184 responses. Math Avg is the unweighted average of the four mathematics datasets. The five-set macro additionally includes GPQA-Diamond. The five-set micro gives each question equal weight. `--panel updates` also accepts a locally reconstructed update panel from the companion benchmark.

## Attribution and scope

The package contains the study's implementations and budget-matched adaptations of GRPO (Shao et al.), DAPO (Yu et al.), MRT (Qu et al.), VinePPO (Kazemnejad et al.), SCoRe (Kumar et al.) and the additional RISE comparison (Qu et al.). Please cite the original methods, source datasets, model authors and the accompanying study. LoRA follows Hu et al. The math grader retains its original attribution.

Model weights, raw external training and public evaluation datasets, job credentials and machine-specific launch scripts are excluded. Original data, software and model terms continue to apply. No new license over third-party content is implied.
