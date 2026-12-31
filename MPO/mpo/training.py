"""Collection, detached scoring, distributed policy updates and resumable LoRA checkpoints."""

import hashlib
import json
import os
import random
import tempfile
from collections import deque
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from k16_16k.protocol import require, sha

from .budget import allocation
from .config import TRAIN_SHA, learning_rate
from .groups import RolloutGroup, align, balance, collect, harvest, plan_pairs
from .layout import divide
from .reentry import ReentryBuffer
from .sampling import TransformersSampler, VLLMSampler
from .update import score_groups, update


def write_json(path, record):
    with path.open("x") as f:
        json.dump(record, f, ensure_ascii=False, allow_nan=False, indent=2)


class Team:
    """A complete model replica on each device. Gradients are reduced in update()."""

    def __init__(self, device=None):
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        self.local = int(os.environ.get("LOCAL_RANK", 0))
        self.rank = int(os.environ.get("RANK", 0))
        self.active = self.world > 1
        use_gpu = device == "cuda" or (device is None and torch.cuda.is_available())
        if use_gpu:
            torch.cuda.set_device(self.local)
            self.device = torch.device("cuda", self.local)
        else:
            self.device = torch.device("cpu")
        if self.active:
            timeout = timedelta(minutes=90)
            dist.init_process_group(backend="nccl" if use_gpu else "gloo", timeout=timeout)
            self.cpu = (
                dist.new_group(backend="gloo", timeout=timeout) if use_gpu else dist.group.WORLD
            )

    def gather(self, value):
        if not self.active:
            return [value]
        parts = [None] * self.world
        dist.all_gather_object(parts, value, group=self.cpu)
        return parts

    def barrier(self):
        if self.active:
            dist.barrier(group=self.cpu)

    def close(self):
        if self.active:
            dist.destroy_process_group()


def fingerprint(path):
    # Include the local base weights and tokenizer, independently of their location.
    files = [
        p
        for p in path.iterdir()
        if p.is_file() and p.suffix in (".safetensors", ".json", ".model", ".jinja", ".txt", ".bin")
    ]
    require(
        any(p.suffix in (".safetensors", ".bin") for p in files), "Expected local model weights"
    )
    return hashlib.sha256(json.dumps(sorted((p.name, sha(p)) for p in files)).encode()).hexdigest()


def load_rows(args, cfg):
    digest = sha(args.data)
    require(
        digest == TRAIN_SHA or args.allow_custom_data,
        "Training data differ from the frozen DAPO split",
    )
    with args.data.open() as f:
        rows = [json.loads(l) for l in f if l.strip()]
    require(len({r["id"] for r in rows}) == len(rows) > 0, "Expected distinct training IDs")
    for r in rows:
        require(
            isinstance(r["problem"], str) and r["problem"].strip() and r["truth"] is not None,
            "Missing problem or target",
        )
        r["truth"] = str(r["truth"])
    if cfg["seed"] != 42:
        random.Random(cfg["seed"]).shuffle(rows)
    if args.limit is not None:
        require(0 < args.limit <= len(rows), "Limit outside the data")
        rows = rows[: args.limit]
    return rows, digest


def setup(args, cfg, device):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    require(tok.eos_token_id is not None, "Tokenizer must have EOS")
    require(tok.eos_token_id == cfg["eos"] or args.allow_custom_model, "Unexpected backbone EOS")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=dtype,
        attn_implementation=args.attention,
        use_safetensors=True,
    ).to(device)
    if args.resume:
        model = PeftModel.from_pretrained(
            base, args.resume, is_trainable=True, local_files_only=True
        )
    else:
        adapter = LoraConfig(
            task_type="CAUSAL_LM",
            r=cfg["rank"],
            lora_alpha=cfg["alpha"],
            target_modules=cfg["target_modules"],
            lora_dropout=0.0,
            bias="none",
        )
        model = get_peft_model(base, adapter)
    params = [p for p in model.parameters() if p.requires_grad]
    require(
        params and all("lora_" in k for k, p in model.named_parameters() if p.requires_grad),
        "Train LoRA parameters only",
    )
    if dist.is_initialized():
        with torch.no_grad():
            for p in params:
                dist.broadcast(p, src=0)
    if device.type == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    return model, tok, optimizer


class Stream:
    def __init__(self, rows, cfg):
        self.rows = rows
        self.cfg = cfg
        self.buffer = ReentryBuffer(rows, 0)
        self.step = self.generated = self.tokens = self.updates = 0
        self.pending = []
        self.filtered = self.excess = 0

    def next_batch(self):
        slots, allowance = allocation(
            self.cfg, len(self.rows), self.generated, self.buffer.cursor, len(self.buffer.queue)
        )
        if not slots:
            return []
        self.buffer.max_clean = allowance
        plan = self.buffer.plan(slots)
        # A short batch may allow zero clean slots. Harvest for later full batches.
        self.buffer.max_clean = self.cfg["reentry"] * self.cfg["groups"] // 8
        return plan

    def accept(self, groups):
        if self.cfg["method"] != "DAPO":
            return groups
        accepted = [g for g in groups if g.desc["mix"] == "mixed"]
        self.filtered += len(groups) - len(accepted)
        # Phi spends the fixed batch without refill. Qwen3 collects under one
        # frozen policy until it has enough mixed groups or exhausts the stream.
        if self.cfg["family"] != "qwen3":
            return accepted
        self.pending.extend(accepted)
        target = self.cfg["groups"]
        if len(self.pending) < target and self.generated < len(self.rows):
            return []
        self.excess += max(0, len(self.pending) - target)
        keep, self.pending = self.pending[:target], []
        return keep

    def summary(self):
        return dict(
            collection=self.step,
            rollouts=8 * self.generated,
            updates=self.updates,
            original=self.buffer.cursor,
            clean=len(self.buffer.clean),
            queued=len(self.buffer.queue),
            tokens=self.tokens,
            dapo_filtered=self.filtered,
            dapo_excess=self.excess,
            dapo_pending=len(self.pending),
        )

    def state_dict(self):
        return dict(
            **self.summary(),
            queue=list(self.buffer.queue),
            clean_ids=sorted(self.buffer.clean),
            harvested=sorted(self.buffer.harvested),
            pending=[asdict(g) for g in self.pending],
        )

    def restore(self, state):
        self.step = state["collection"]
        self.generated = state["rollouts"] // 8
        self.tokens = state["tokens"]
        self.updates = state["updates"]
        self.filtered = state["dapo_filtered"]
        self.excess = state["dapo_excess"]
        b = self.buffer
        b.cursor = state["original"]
        b.orig = {x["id"] for x in self.rows[: b.cursor]}
        b.clean = set(state["clean_ids"])
        b.harvested = set(state["harvested"])
        b.queue = deque(state["queue"])
        self.pending = [RolloutGroup(**x) for x in state["pending"]]
        require(
            b.clean <= b.harvested <= b.orig
            and b.cursor + len(b.clean) == self.generated
            and len(b.queue) == len(b.harvested) - len(b.clean),
            "Inconsistent checkpoint cursor or FIFO",
        )
        require(
            self.summary() == {k: state[k] for k in self.summary()}, "Checkpoint counters changed"
        )


def save_adapter(model, path):
    model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)


def checkpoint(root, model, optimizer, stream, identity, team):
    rng = dict(
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state() if team.device.type == "cuda" else None,
    )
    states = team.gather(rng)
    target = root / f"step-{stream.step:05d}"
    if team.rank == 0:
        require(not target.exists(), "Refusing to replace a checkpoint")
        with tempfile.TemporaryDirectory(dir=root) as folder:
            stage = Path(folder)
            save_adapter(model, stage)
            torch.save({"optimizer": optimizer.state_dict(), "rng": states}, stage / "optimizer.pt")
            write_json(stage / "stream.json", stream.state_dict())
            hashes = {
                name: sha(stage / name)
                for name in (
                    "adapter_model.safetensors",
                    "adapter_config.json",
                    "optimizer.pt",
                    "stream.json",
                )
            }
            write_json(stage / "checkpoint.json", {"identity": identity, "sha256": hashes})
            stage.rename(target)
    team.barrier()
    return target


def validate_checkpoint(path, identity):
    manifest = json.loads((path / "checkpoint.json").read_bytes())
    require(
        manifest["identity"] == identity,
        "Resume requires the same model, data, configuration and rank count",
    )
    for name in ("adapter_model.safetensors", "adapter_config.json", "optimizer.pt", "stream.json"):
        require(sha(path / name) == manifest["sha256"][name], "Checkpoint mismatch in " + name)


def restore(path, optimizer, stream, team):
    stream.restore(json.loads((path / "stream.json").read_bytes()))
    state = torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    rng = state["rng"][team.rank]
    torch.set_rng_state(rng["cpu"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"])


def optimize(stream, model, optimizer, tok, plan, groups, team):
    cfg = stream.cfg
    payload = stream.accept(groups)
    if not payload:
        return []
    # DAPO can include groups from prior collections under the same policy.
    work_plan = plan if cfg["method"] != "DAPO" else [(None, "problem")] * len(payload)
    keys = list(range(len(payload)))
    batches = divide(keys, [v for _, v in work_plan], cfg["update_groups"], cfg["layout"])
    pairs = plan_pairs(cfg, work_plan, payload, tok, stream.step)
    owned = {}
    for sub, batch in enumerate(batches):
        owners = balance(batch, payload, team.world, stream.step + sub, cfg["weight"])
        for k in batch:
            if owners[k] == team.rank:
                owned[k] = payload[k].on_device(team.device, stream.step)
    # Score every PPO minibatch before making any parameter change.
    for reference in (False, True):
        for batch in batches:
            score_groups(
                model,
                tok,
                [owned[k] for k in batch if k in owned],
                reference=reference,
                temperature=cfg["temperature"],
                micro=cfg["micro"],
                sort_lengths=cfg["sort_lengths"],
            )
    metrics = []
    lr = learning_rate(cfg, stream.generated * 8, stream.step, len(stream.rows))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    for batch in batches:
        local = [k for k in batch if k in owned]
        prepared = [
            align(tok, cfg["prompt"], work_plan[k][0], p, owned[k], team.device)
            for k in local
            for p in pairs.get(k, ())
        ]
        stats = update(
            model,
            tok,
            optimizer,
            [owned[k] for k in local],
            prepared,
            version=stream.step,
            method=cfg["method"],
            weight=cfg["weight"],
            ref_beta=cfg["ref_beta"],
            temperature=cfg["temperature"],
            cap=cfg["cap"],
            micro_batch_size=cfg["micro"],
            aux_loss=cfg["loss"],
            distributed=team.active,
            measure_entropy=False,
            sort_lengths=cfg["sort_lengths"],
            k3_clip=cfg["k3_clip"],
            aux_gate_mode=cfg["guard"],
        )
        stream.updates += 1
        metrics.append(dict(update=stream.updates, groups=len(batch), lr=lr, **stats))
    return metrics


def train(args, cfg, team):
    rows, digest = load_rows(args, cfg)
    signature = team.gather(fingerprint(args.model) if team.rank == 0 else None)[0]
    identity = dict(
        recipe=cfg,
        data_sha256=digest,
        examples=len(rows),
        base_sha256=signature,
        world=team.world,
        device=team.device.type,
        attention=args.attention,
        backend=args.backend,
    )
    if args.resume:
        validate_checkpoint(args.resume, identity)
    if team.rank == 0:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / "run.json", identity)
    team.barrier()
    stream = Stream(rows, cfg)
    sampler = None
    try:
        if args.backend == "vllm":
            require(team.device.type == "cuda", "vLLM training requires CUDA")
            sampler = VLLMSampler(args.model, cfg, team.local, args.gpu_memory, args.rollout_python)
        model, tok, optimizer = setup(args, cfg, team.device)
        if sampler is None:
            sampler = TransformersSampler(model, tok, cfg)
        if args.resume:
            restore(args.resume, optimizer, stream, team)
        last = None
        while not args.max_collections or stream.step < args.max_collections:
            plan = stream.next_batch()
            if not plan:
                break
            with tempfile.TemporaryDirectory() as work:
                if args.backend == "vllm":
                    save_adapter(model, Path(work))
                sampler.install(stream.step, Path(work))
            stream.step += 1
            local = collect(
                cfg,
                plan,
                team.rank,
                team.world,
                stream.step,
                stream.generated,
                len(rows),
                tok,
                sampler,
            )
            groups = sorted((g for part in team.gather(local) for g in part), key=lambda g: g.index)
            require(
                [g.index for g in groups] == list(range(len(plan))),
                "Missing or duplicate rollout group",
            )
            require(
                all(len(g.responses) == len(g.rewards) == 8 for g in groups), "Incomplete group"
            )
            if cfg["reentry"]:
                harvest(stream.buffer, plan, groups)
            stream.generated += len(groups)
            stream.tokens += sum(sum(g.desc["lengths"]) for g in groups)
            metrics = optimize(stream, model, optimizer, tok, plan, groups, team)
            if team.rank == 0:
                event = dict(
                    **stream.summary(),
                    reward=sum(sum(g.rewards) for g in groups) / (len(groups) * 8),
                    subbatches=metrics,
                    ids=[r["id"] for r, _ in plan],
                    views=[v for _, v in plan],
                )
                with (args.out / "updates.jsonl").open("a") as fp:
                    print(json.dumps(event, allow_nan=False), file=fp)
                print(stream.summary(), flush=True)
            if stream.step % args.save_every == 0 or stream.generated == len(rows):
                last = checkpoint(args.out, model, optimizer, stream, identity, team)
        if not last or last.name != f"step-{stream.step:05d}":
            last = checkpoint(args.out, model, optimizer, stream, identity, team)
        validate_checkpoint(last, identity)
        if team.rank == 0:
            finished = stream.generated >= len(rows) and (
                not cfg["full_coverage"] or stream.buffer.cursor == len(rows)
            )
            write_json(
                args.out / "summary.json",
                dict(**stream.summary(), complete=finished, checkpoint=last.name),
            )
            print("Adapter", last, flush=True)
    finally:
        if sampler:
            sampler.close()
