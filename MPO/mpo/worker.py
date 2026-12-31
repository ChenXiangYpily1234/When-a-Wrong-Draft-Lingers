"""Child process for vLLM sampling with the original BF16 policy merge."""

import json
import socket
import sys
import traceback
from pathlib import Path

from k16_16k.protocol import require, sha


def serve(conn):
    version = -1
    llm = None

    def respond(req):
        nonlocal version, llm, cfg, base
        cmd = req["command"]
        if cmd == "initialize":
            from vllm import LLM

            base = req["model"]
            cfg = req["settings"]
            llm = LLM(
                model=base,
                dtype="bfloat16",
                load_format="safetensors",
                seed=cfg["seed"],
                generation_config="vllm",
                gpu_memory_utilization=req["memory"],
                max_model_len=6144 if cfg["prompt"] == "a" else 8192,
                max_num_seqs=128,
                max_num_batched_tokens=16384,
                enable_prefix_caching=False,
                worker_extension_cls="mpo.resident_merge.ResidentMergeWorker",
                disable_log_stats=True,
            )
            require(llm.get_tokenizer().eos_token_id == cfg["eos"], "Unexpected EOS")
            return {"ready": True}
        if cmd == "install":
            step = req["version"]
            require(step >= 0 and step > version, "Policy version must advance")
            digest = sha(Path(req["path"]) / "adapter_model.safetensors")
            require(digest == req["digest"], "Policy hash mismatch")
            count = llm.collective_rpc("mpo_install_adapter", args=(base, req["path"]))
            require(len(count) == 1 and count[0] > 0, "Expected one worker with LoRA factors")
            version = step
            return {"version": version, "digest": digest}
        require(
            cmd == "generate" and version >= 0 and req["version"] == version,
            "Missing or stale policy",
        )
        from vllm import SamplingParams

        jobs = [dict(prompt_token_ids=x) for x in req["prompts"]]
        params = [
            SamplingParams(
                max_tokens=cfg["cap"],
                temperature=cfg["temperature"],
                top_p=cfg["top_p"],
                top_k=cfg["top_k"],
                seed=seed,
                stop_token_ids=cfg["stop_ids"],
            )
            for seed in req["seeds"]
        ]
        generated = llm.generate(jobs, params, use_tqdm=False)
        outputs = []
        for job, row in zip(jobs, generated, strict=True):
            require(list(row.prompt_token_ids) == job["prompt_token_ids"], "Prompt changed")
            y = row.outputs[0]
            require(
                y.finish_reason in ("stop", "length") and len(y.token_ids) > 0,
                "Incomplete generation",
            )
            outputs.append(list(y.token_ids))
        return {"version": version, "ids": outputs}

    cfg = base = None
    with conn.makefile("rb") as fp:
        for line in fp:
            try:
                reply = respond(json.loads(line))
            except Exception:
                conn.sendall(json.dumps({"error": traceback.format_exc()}).encode() + b"\n")
                return
            conn.sendall(json.dumps(reply, separators=(",", ":")).encode() + b"\n")


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as sock:
        serve(sock)
