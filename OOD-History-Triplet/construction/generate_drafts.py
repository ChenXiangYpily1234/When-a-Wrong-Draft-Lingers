"""Optional sampling of new candidate drafts. Published data use the archived bank."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from construction.draft_filters import accepted, initial


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, choices=["natural", "small"])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.rank < args.world:
        p.error("Invalid shard")
    if args.output.exists():
        p.error("Use a fresh output path")
    from vllm import LLM, SamplingParams

    engine = LLM(
        model=str(args.model),
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.62,
        max_num_seqs=256,
        enforce_eager=True,
        seed=42,
    )
    tok = engine.get_tokenizer()
    small = args.source == "small"
    rows = json.loads((HERE / "pool.json").read_bytes())[args.rank :: args.world]
    with args.output.open("x") as f:
        for k in range(3 if small else 5):
            if not rows:
                break
            requests = [
                tok.apply_chat_template(
                    [
                        {
                            "role": "user",
                            "content": x["problem"]
                            + "\nSolve step by step with concise reasoning. Put your final answer in \\boxed{}.",
                        }
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for x in rows
            ]
            outputs = engine.generate(
                requests,
                SamplingParams(
                    n=4,
                    temperature=0.95,
                    top_p=0.97,
                    max_tokens=1536,
                    seed=(503 if small else 107) + k * 4,
                ),
                use_tqdm=False,
            )
            retry = []
            for x, o in zip(rows, outputs, strict=True):
                good = 0
                for j, y in enumerate(o.outputs):
                    h = dict(
                        id=x["id"],
                        text=y.text.strip(),
                        stop=y.finish_reason,
                        n=len(y.token_ids),
                        round=k,
                        index=j,
                    )
                    if small:
                        h["source"] = "small"
                    h["valid"] = initial(h, x["truth"])
                    good += h["valid"]
                    if accepted(h, x["truth"]):
                        print(json.dumps(h, ensure_ascii=False), file=f)
                if not good:
                    retry.append(x)
            if not (small and k == 0):
                rows = retry
            f.flush()


if __name__ == "__main__":
    main()
