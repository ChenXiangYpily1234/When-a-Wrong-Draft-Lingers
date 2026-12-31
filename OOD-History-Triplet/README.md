# OOD-History-Triplet

**825 questions · 3 controlled views · 16 draws per view**

This is the frozen `v3_neutral` evaluation for *When a Wrong Draft Lingers*. It tests how an obsolete draft changes a model's ability to continue from a valid intermediate state. A separate 300-question update intervention is described [below](#supplemental-update-panel).

Each row in [triplets.json](triplets.json) supplies the same problem, reference answer and working state for three prompts.

| View | History shown to the model |
|---|---|
| Clean | The history block is omitted |
| Unrelated | A failed draft from a different problem |
| Wrong | A failed draft from this problem |

The data contain 286 MATH-500 questions at levels 3–5 and 539 OlympiadBench questions. The two drafts share a generator. Their lengths differ by at most five tokens under each of the three tokenizers. See the [data card](DATA_CARD.md) for the schema, exclusions, limitations and source credits.

## Start here

Use Python 3.11 on Linux. Run commands from this directory. The first command needs only the standard library. It checks the checksums and core data constraints.

```bash
python verify.py
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py --stats
python construction/rebuild.py
python updates/rebuild.py
python -m unittest discover -s tests -v
```

`construction/rebuild.py` reproduces the exact bytes of `triplets.json` from the 917-item pool and 5,453 retained drafts. It runs offline with the included token lengths. The expected SHA-256 is `c45ba4bf14d84cf1cf2ba070e9ad9cb47994ec656b8a2873c98c594d00f17f4d`.

To inspect three plain-text prompts without loading a model, run

```bash
python infer.py --backend prompts --family qwen3 --limit 1 --draws 1 --output example.jsonl
```

Each exported line includes the question ID, dataset, view, draw seed and prompt. Reference labels stay in the dataset file. The prompts may themselves contain wrong answers.

## Generate and score

Use locally obtained model files. Replace the example environment variables with your own model directories. The reference backend uses vLLM on a BF16-capable GPU. Install a PyTorch build that matches the local driver and the vLLM release.

```bash
python -m pip install -r requirements-vllm.txt
export BASE_MODEL=./models/Qwen3-4B-Base
python infer.py --family qwen3 --model "$BASE_MODEL" --output base.jsonl
python score.py --workers 8 --out base_scores base.jsonl
```

The same entry point handles a saved PEFT LoRA. For example, if the companion code package wrote a step-101 adapter, run

```bash
export ADAPTER=../MPO/outputs/mpo/step-00101
python infer.py --family qwen3 --model "$BASE_MODEL" --adapter "$ADAPTER" --output mpo.jsonl
python score.py --workers 8 --out mpo_scores mpo.jsonl
python compare.py base_scores/scores.npz mpo_scores/scores.npz
```

Use `--family phi4` for Phi-4-mini-Instruct or `--family qwen25` for Qwen2.5-7B-Instruct. Chat models use their local tokenizer templates. The three prompt renderings appear in [prompts.txt](prompts.txt). The frozen implementation is [v3_neutral.py](k16_16k/v3_neutral.py).

For eight independent GPU workers, use the same arguments on every worker, one output file per shard. Run the block in Bash with eight visible GPUs.

```bash
set -e
mkdir base_shards
pids=()
for rank in {0..7}; do
  CUDA_VISIBLE_DEVICES=$rank python infer.py --family qwen3 --model "$BASE_MODEL" \
    --rank "$rank" --world 8 --output "base_shards/rank$rank.jsonl" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
python score.py --workers 8 --out base_sharded_scores base_shards/*.jsonl
```

Use `--tp` for tensor parallelism within one vLLM process. If GPU memory is limited, reduce `--batch-size`. A short check can use `--limit 2 --draws 1 --max-tokens 64` for inference and the same `--limit 2 --draws 1` for scoring. An optional Transformers backend is available through `--backend hf` with `requirements-hf.txt`. Reduced grids and HF decoding are marked as non-reference runs. Sampling can differ across engines, batching and devices even with matching seeds.

## Interpret a score

The reference setting uses 42–57 inclusive, temperature 0.7, top-p 0.95, top-k disabled, repetition penalty 1 and up to 16,384 generated tokens. Qwen3 Base also stops at a blank line followed by `Problem:`, `Question:` or `---`. A complete run has 39,600 responses per policy.

- **Avg@16** averages binary correctness over the 16 samples for each question, then averages over questions.
- **Pass@16** gives a question credit if any of its 16 samples is correct.
- **G_sem** is Unrelated minus Wrong in percentage points. **G_total** is Clean minus Wrong. A smaller gap can accompany a drop in Unrelated. Report the view scores alongside gaps.
- **D** in `compare.py` is the control gap minus the candidate gap. Other paired differences are candidate minus control.
- `score.py` writes `summary.json` and `scores.npz`. The summary reports percentages except for counts and mean token length. The arrays retain IDs, draw seeds and per-draw flags. Missing keys, duplicates and conflicting run metadata cause an error. All requested keys must be present. Invalid or truncated answers remain in the denominator.
- `compare.py` uses the frozen paired procedure in `k16_16k/paired.py`, with 20,000 question-level resamples, percentile 95% intervals and two-sided sign flips with plus-one correction. Multiple candidates passed together form one Holm family per metric. These intervals describe evaluation questions conditional on a checkpoint.
- `reference/` contains three archived Base summaries as per-question arrays. Run `python verify.py --stats` to read them. For example, the Qwen3 Base scores round to 49.83, 31.09 and 23.00 percent for Clean, Unrelated and Wrong.

The scorer accepts local JSONL or JSONL.gz. Provide `id`, `view`, `seed`, `text`, `n` (generated tokens) and `stop` (`length` or `stop`). Public panels also need `dataset`. Keep the metadata produced by `infer.py` for alignment checks. The archived symbolic grader is intended for trusted offline model outputs. Use a low-privilege isolated process for external submissions.

## Supplemental update panel

The update intervention uses a separate selection, four views and eight draws per view. It measures responses to explicitly active, discarded and unmarked edits against a no-update control. Its scores have a different estimand from the triplet results. See [updates/README.md](updates/README.md) for reconstruction, the four excluded zero-answer cases and scoring.

## Contents and historical records

- [construction/README.md](construction/README.md) covers overlap filtering, state extraction, draft sampling and deterministic matching.
- [FREEZE_MANIFEST.json](FREEZE_MANIFEST.json) preserves the historical record, including paths and hashes of earlier workers. The data and neutral renderer retain their original paths and bytes. Former job launchers and external public data are represented by provenance hashes. Use `SHA256SUMS` for the files actually distributed here.
- The companion MPO code package contains the policy trainers, public data preparation, and independent arithmetic replay for the paper table. This benchmark package works on its own.
