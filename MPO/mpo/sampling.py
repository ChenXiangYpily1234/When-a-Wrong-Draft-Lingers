"""Local sampling backends. A vLLM worker is isolated from torchrun's process group."""

import json
import os
import socket
import subprocess
import sys

from k16_16k.protocol import sha

from .config import ROOT


class TransformersSampler:
    """Portable serial implementation with one generator seed per sample."""

    def __init__(self, model, tok, cfg):
        from transformers import GenerationConfig

        self.model = model
        self.device = next(model.parameters()).device
        self.params = GenerationConfig(
            do_sample=True,
            temperature=cfg["temperature"],
            top_p=cfg["top_p"],
            top_k=0,
            max_new_tokens=cfg["cap"],
            eos_token_id=cfg["stop_ids"] if tok.eos_token_id == cfg["eos"] else tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
        self.version = -1

    def install(self, step, path=None):
        self.model.eval()
        self.version = step

    def generate(self, prompts, seeds):
        import torch

        if self.version < 0:
            raise RuntimeError("No installed policy")
        out = []
        with torch.no_grad():
            for ids, seed in zip(prompts, seeds, strict=True):
                torch.manual_seed(seed)
                tokens = torch.tensor([ids], dtype=torch.long, device=self.device)
                size = getattr(self.model.config, "max_position_embeddings", None)
                if size and len(ids) + self.params.max_new_tokens > size:
                    raise ValueError("Prompt exceeds model context")
                y = self.model.generate(
                    input_ids=tokens,
                    attention_mask=torch.ones_like(tokens),
                    generation_config=self.params,
                )
                out.append(y[0, len(ids) :].tolist())
        return out

    def close(self):
        pass


class VLLMSampler:
    """One colocated sampler per rank. Synchronize immutable-base + current LoRA."""

    def __init__(self, model_path, cfg, local_rank, gpu_memory, python=None):
        env = os.environ.copy()
        visible = env.get("CUDA_VISIBLE_DEVICES")
        gpu = visible.split(",")[local_rank] if visible else str(local_rank)
        for name in list(env):
            if name.startswith(
                (
                    "TORCHELASTIC_",
                    "ROLE_",
                    "GROUP_",
                    "LOCAL_",
                    "MASTER_",
                    "RANK",
                    "WORLD_SIZE",
                    "TORCH_NCCL_",
                )
            ):
                env.pop(name)
        env.update(
            CUDA_VISIBLE_DEVICES=gpu,
            VLLM_WORKER_MULTIPROC_METHOD="spawn",
            TOKENIZERS_PARALLELISM="false",
        )
        if python:
            env.pop("PYTHONPATH", None)
        self.sock, other = socket.socketpair()
        self.sock.settimeout(1800)
        self.file = self.sock.makefile("rb")
        self.version = -1
        try:
            self.process = subprocess.Popen(
                [str(python or sys.executable), "-m", "mpo.worker", str(other.fileno())],
                pass_fds=(other.fileno(),),
                cwd=ROOT,
                env=env,
            )
        finally:
            other.close()
        try:
            self.rpc(
                command="initialize",
                model=str(model_path.resolve()),
                settings=cfg,
                memory=gpu_memory,
            )
        except BaseException:
            self.close()
            raise

    def rpc(self, **obj):
        self.sock.sendall(json.dumps(obj, separators=(",", ":")).encode() + b"\n")
        data = self.file.readline()
        if not data:
            raise RuntimeError("vLLM worker exited, check worker stderr")
        reply = json.loads(data)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def install(self, step, path):
        digest = sha(path / "adapter_model.safetensors")
        reply = self.rpc(command="install", version=step, path=str(path.resolve()), digest=digest)
        if reply["version"] != step or reply["digest"] != digest:
            raise RuntimeError("Policy mismatch")
        self.version = step

    def generate(self, prompts, seeds):
        reply = self.rpc(command="generate", prompts=prompts, seeds=seeds, version=self.version)
        if self.version < 0 or self.version != reply["version"]:
            raise RuntimeError("Stale rollout")
        return reply["ids"]

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.file.close()
        self.sock.close()
        try:
            self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=30)
