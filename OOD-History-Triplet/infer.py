"""Generate local predictions or export model-input prompts. The output has no reference labels."""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

from k16_16k.protocol import (
    CAP,
    EOS,
    MODELS,
    arguments,
    load,
    requests,
    require,
    sha,
    stops,
)


@contextmanager
def new_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as d:
        part = Path(d) / "part"
        with part.open("x", encoding="utf-8") as f:
            yield f
        os.link(part, path)


def batch_jobs(jobs, size):
    it = iter(jobs)
    while batch := list(islice(it, size)):
        yield batch


def vllm_backend(args):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    engine = LLM(
        model=str(args.model),
        dtype="bfloat16",
        generation_config="vllm",
        gpu_memory_utilization=args.gpu_memory,
        max_model_len=args.context,
        max_num_seqs=args.batch_size,
        max_num_batched_tokens=max(16384, args.batch_size),
        enable_prefix_caching=True,
        seed=42,
        enable_lora=bool(args.adapter),
        max_lora_rank=32,
        tensor_parallel_size=args.tp,
    )
    tok = engine.get_tokenizer()
    req = LoRARequest("policy", 1, str(args.adapter.resolve())) if args.adapter else None

    def generate(batch):
        params = [
            SamplingParams(
                seed=meta["seed"],
                max_tokens=args.max_tokens,
                temperature=0.7,
                repetition_penalty=1.0,
                top_p=0.95,
                top_k=-1,
                stop_token_ids=[tok.eos_token_id],
                stop=stops(args.panel, args.family),
            )
            for meta, _ in batch
        ]
        outs = engine.generate(
            [{"prompt_token_ids": ids} for _, ids in batch],
            params,
            lora_request=req,
            use_tqdm=False,
        )
        for o in outs:
            if req:
                require(
                    o.lora_request and o.lora_request.lora_int_id == 1, "LoRA missing on output"
                )
            y = o.outputs[0]
            yield dict(text=y.text, n=len(y.token_ids), stop=y.finish_reason, reason=y.stop_reason)

    return tok, generate


def hf_backend(args):
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        GenerationConfig,
        StoppingCriteria,
        StoppingCriteriaList,
    )

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, local_files_only=True)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, args.adapter, is_trainable=False, local_files_only=True
        )
    model.to(device).eval()
    markers = stops(args.panel, args.family) or []

    class StopText(StoppingCriteria):
        def __init__(self, start):
            self.start = start

        def __call__(self, input_ids, scores, **kwargs):
            tail = tok.decode(
                input_ids[0, max(self.start, input_ids.shape[1] - 32) :], skip_special_tokens=True
            )
            return any(m in tail for m in markers)

    config = GenerationConfig(
        do_sample=True,
        temperature=0.7,
        top_p=0.95,
        top_k=0,
        repetition_penalty=1.0,
        max_new_tokens=args.max_tokens,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
    )

    @torch.no_grad()
    def generate(batch):
        for meta, ids in batch:
            torch.manual_seed(meta["seed"])
            x = torch.tensor([ids], device=device)
            context_limit = getattr(model.config, "max_position_embeddings", None)
            if context_limit:
                require(
                    len(ids) + args.max_tokens <= context_limit,
                    "Context too long for HF checkpoint",
                )
            generated = model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                generation_config=config,
                stopping_criteria=StoppingCriteriaList([StopText(len(ids))] if markers else []),
            )
            out = generated[0, len(ids) :].tolist()
            text = tok.decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            reason = next((m for m in markers if m in text), None)
            if reason:
                text = text.split(reason, 1)[0]
            elif out and out[-1] == tok.eos_token_id:
                reason = tok.eos_token_id
            yield dict(
                text=text,
                n=len(out),
                stop="stop" if reason is not None else "length",
                reason=reason,
            )

    return tok, generate


def main():
    p = arguments(__doc__)
    p.add_argument("--family", required=True, choices=MODELS)
    p.add_argument(
        "--model", type=Path, help="local backbone, optional for raw Qwen3 prompt export"
    )
    p.add_argument("--adapter", type=Path, help="PEFT directory, omit for Base")
    p.add_argument("--backend", choices=("vllm", "hf", "prompts"), default="vllm")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-tokens", type=int, default=CAP)
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--batch-size", type=int, default=384)
    p.add_argument("--gpu-memory", type=float, default=0.88)
    p.add_argument("--tp", type=int, default=1, help="tensor parallel size per vLLM engine")
    p.add_argument("--device", help="HF device, e.g. cpu or cuda:0")
    p.add_argument("--rank", type=int, default=0, help="question shard, zero-based")
    p.add_argument("--world", type=int, default=1)
    args = p.parse_args()
    rows, seeds, digest, full = load(args)
    require(0 <= args.rank < args.world <= len(rows), "Invalid shard")
    require(0 < args.max_tokens <= CAP and args.batch_size > 0 and args.tp > 0, "Invalid size")
    require(not args.output.exists(), "Output already exists")
    export = args.backend == "prompts"
    if not export or args.family != "qwen3":
        require(args.model and args.model.is_dir(), "Supply a local --model directory")
    if args.adapter:
        require(
            (args.adapter / "adapter_model.safetensors").is_file(),
            "Expected a PEFT adapter with safetensors",
        )
    if export:
        tok = None
        if args.family != "qwen3":
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    else:
        tok, generate = (vllm_backend if args.backend == "vllm" else hf_backend)(args)
        require(tok.eos_token_id is not None, "Tokenizer needs an EOS token")
    profile = bool(
        full
        and args.max_tokens == CAP
        and args.backend == "vllm"
        and tok.eos_token_id == EOS[args.family]
    )
    base_id = (
        sha(args.model / "config.json")
        if args.model and (args.model / "config.json").is_file()
        else None
    )
    policy = sha(args.adapter / "adapter_model.safetensors") if args.adapter else "base"
    jobs = requests(args.panel, rows, seeds, args.family, tok, args.rank, args.world)
    done = 0
    with new_output(args.output) as f:
        for batch in batch_jobs(jobs, args.batch_size):
            encoded = []
            for meta, text in batch:
                meta.update(
                    panel=args.panel,
                    family=args.family,
                    adapter=policy,
                    base_id=base_id,
                    backend=args.backend,
                    data_sha256=digest,
                    prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    max_tokens=args.max_tokens,
                    paper_settings=profile,
                )
                if export:
                    print(json.dumps(dict(meta, prompt=text), ensure_ascii=False), file=f)
                    continue
                ids = tok.encode(text, add_special_tokens=False)
                require(
                    0 < len(ids) <= 16384 and len(ids) + args.max_tokens <= args.context,
                    "Prompt length outside context",
                )
                encoded.append((meta, ids))
            if not export:
                for (meta, ids), result in zip(encoded, generate(encoded), strict=True):
                    require(
                        0 < result["n"] <= args.max_tokens and result["stop"] in ("stop", "length"),
                        "Incomplete output",
                    )
                    print(
                        json.dumps(dict(meta, input_n=len(ids), **result), ensure_ascii=False),
                        file=f,
                    )
            done += len(batch)
            f.flush()
            print(f"{done} requests processed", flush=True)
    print(args.output, sha(args.output))


if __name__ == "__main__":
    main()
