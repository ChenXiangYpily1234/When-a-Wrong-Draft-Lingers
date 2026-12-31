"""Apply verified BF16 policy versions inside a veRL/vLLM rollout worker."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file


def read_adapter(folder):
    folder = Path(folder)
    config = json.loads((folder / "adapter_config.json").read_text())
    forbidden = (
        "use_dora",
        "use_rslora",
        "fan_in_fan_out",
        "rank_pattern",
        "alpha_pattern",
        "modules_to_save",
        "lora_bias",
    )
    if config["peft_type"] != "LORA" or any(config.get(k) for k in forbidden):
        raise ValueError("expected plain LoRA")
    factors = {}
    for key, tensor in load_file(folder / "adapter_model.safetensors").items():
        name, sep, side = key.partition(".lora_")
        if (
            not sep
            or not name.startswith("base_model.model.")
            or side not in {"A.weight", "B.weight"}
        ):
            raise ValueError(f"unexpected LoRA key {key}")
        factors.setdefault(name.removeprefix("base_model.model.") + ".weight", {})[side[0]] = tensor
    if not factors or any(set(x) != {"A", "B"} for x in factors.values()):
        raise ValueError("missing LoRA factors")
    return config["lora_alpha"] / config["r"], factors


@torch.no_grad()
def install(worker, base_dir, folder):
    model = worker.model_runner.model
    device = next(model.parameters()).device
    scale, factors = read_adapter(folder)
    immutable = getattr(worker, "_mpo_immutable_target_weights", None)
    if immutable is None:
        immutable = {}
        for shard in sorted(Path(base_dir).glob("model*.safetensors")):
            with safe_open(shard, framework="pt", device="cpu") as source:
                for name in sorted(set(source.keys()) & factors.keys()):
                    tensor = source.get_tensor(name)
                    if tensor.dtype != torch.bfloat16:
                        raise ValueError(f"unexpected dtype {name}")
                    immutable[name] = tensor.to(device)
        worker._mpo_immutable_target_weights = immutable
    if set(immutable) != set(factors):
        raise ValueError("LoRA weights do not match immutable tensors")

    def stream():
        for name, weight in immutable.items():
            pair = factors[name]
            a, b = (
                pair["A"].to(device=device, dtype=torch.float32),
                pair["B"].to(device=device, dtype=torch.float32),
            )
            if (b.shape[0], a.shape[1]) != weight.shape or b.shape[1] != a.shape[0]:
                raise ValueError(f"LoRA shape mismatch for {name}")
            yield name, torch.addmm(weight.float(), b, a, alpha=scale).to(torch.bfloat16)

    original = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        loaded = model.load_weights(stream())
        expected = {
            name.replace(".q_proj.", ".qkv_proj.")
            .replace(".k_proj.", ".qkv_proj.")
            .replace(".v_proj.", ".qkv_proj.")
            .replace(".gate_proj.", ".gate_up_proj.")
            .replace(".up_proj.", ".gate_up_proj.")
            for name in factors
        }
        if set(loaded) != expected:
            raise ValueError(
                f"vLLM loaded unexpected names: missing={expected - set(loaded)}, extra={set(loaded) - expected}"
            )
        torch.cuda.synchronize(device)
    finally:
        torch.set_float32_matmul_precision(original)
    return len(factors)


class ResidentMergeWorker:
    def mpo_install_adapter(self, base_dir, folder):
        return install(self, base_dir, folder)
