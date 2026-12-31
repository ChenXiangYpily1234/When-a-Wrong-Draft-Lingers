"""CPU tests using generated fixtures and real gradients. No model downloads."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from mpo.budget import allocation
from mpo.config import METHODS, recipe
from mpo.credit import mrt_credit, score_credit, vine_credit
from mpo.dapo import shaped_reward
from mpo.grad_guard import combine
from mpo.groups import collect, harvest
from mpo.kernels import screen
from mpo.layout import divide, screen_enabled
from mpo.training import Stream, Team, optimize, setup
from mpo.update import clipped_surrogate
from tiny_fixture import create
from torch.nn import functional as F


class MathTests(unittest.TestCase):
    def test_kl_teacher_detached(self):
        torch.manual_seed(310)
        x, y = [torch.randn(137, 23, requires_grad=True) for _ in range(2)]
        loss = screen(x, y)
        expected = F.kl_div(y.log_softmax(-1), x.detach().softmax(-1), reduction="batchmean")
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNone(x.grad)
        torch.testing.assert_close(
            y.grad, (y.detach().softmax(-1) - x.detach().softmax(-1)) / len(x)
        )

    def test_cap(self):
        x = torch.tensor([1.0, 0.0])
        info = combine(x, torch.tensor([-100.0, 0.0]), 0.05, 0.2)
        self.assertAlmostEqual(info["screen_to_rl_ratio"], 0.2)
        self.assertAlmostEqual(x[0].item(), 0.8)
        zero = torch.zeros_like(x)
        combine(zero, x, 0.05, 0.2)
        self.assertEqual(float(zero.norm()), 0.0)

    def test_credit(self):
        a, b = score_credit([0, 0, 1, 1], [0, 1, 1, 0], stage=1)
        self.assertTrue(all(x.advantage == 0 and x.reference_beta == 0.1 for x in a))
        self.assertEqual([x.advantage for x in b], [-0.5, 0.5, 0.5, -0.5])
        a, b = score_credit([0, 0, 1, 1], [0, 1, 1, 0], stage=2)
        self.assertEqual([x.advantage for x in b], [-0.5, 1.5, 0.5, -1.5])
        self.assertEqual(mrt_credit([1, 0], [0, 1], [[1, 1], [0, 0]]), (1.0, -1.0))
        self.assertEqual(
            vine_credit([1, 0], [0, 1], [[1, 1], [0, 0]], [4, 4], [2, 2]),
            [[0.5, 0.5, 0, 0], [-0.5, -0.5, 0, 0]],
        )
        self.assertEqual(shaped_reward(1, 2048), 0.0)
        self.assertEqual(shaped_reward(1, 1792), 0.5)
        loss, _, _ = clipped_surrogate(torch.tensor([1.0]), torch.tensor([0.0]), 1.0, 1.28)
        self.assertAlmostEqual(float(loss.item()), -1.28)

    def test_layout(self):
        self.assertFalse(screen_enabled("clean", "mixed", "mixed_suffix"))
        self.assertTrue(screen_enabled("clean", "all_correct", "all_groups"))
        batches = divide(list(range(192)), ["clean"] * 24 + ["problem"] * 168, 48, "balanced")
        self.assertEqual([sum(k < 24 for k in b) for b in batches], [6] * 4)

    def test_budgets(self):
        for family, method, expected in [
            ("qwen3", "MPO", (101, 394, 151008)),
            ("qwen3", "MPO-0", (88, 345, 132336)),
            ("qwen25", "MPO", (101, 394, 151008)),
            ("phi4", "MPO", (87, 87, 132336)),
            ("qwen25", "GRPO", (2068, 2068, 132336)),
            ("qwen3", "GRPO", (88, 345, 132336)),
        ]:
            c = recipe(family, method)
            orig = gen = step = updates = queued = 0
            while True:
                n, k = allocation(c, 16542, gen, orig, queued)
                if not n:
                    break
                orig += n - min(k, queued)
                step += 1
                gen += n
                queued = 100000
                updates += (n + c["update_groups"] - 1) // c["update_groups"]
            self.assertEqual((step, updates, gen * 8), expected, (family, method))


class Scripted:
    """Known outcomes ensure that every objective receives a nonconstant signal."""

    def __init__(self, tok):
        self.tok = tok
        self.draws = 0

    def generate(self, prompts, seeds):
        result = []
        for i, seed in enumerate(seeds):
            self.draws += 1
            # Distinct histories for CrossQ, and at least 32 tokens after a valid cut.
            step = "First add one . " if i % 2 == 0 else ("Now add " + str(1 + seed % 7) + " . ")
            answer = r"\boxed{2}" if i % 2 == 0 else r"\boxed{3}"
            text = step * 18 + answer
            result.append(self.tok.encode(text, add_special_tokens=False))
        return result


class UpdateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        path = Path(cls.tmp.name) / "fixture"
        create(path)
        cls.t = Team("cpu")
        cls.rows = [json.loads(x) for x in (path / "train.jsonl").read_text().splitlines()]
        cls.args = SimpleNamespace(
            model=path / "model", resume=None, allow_custom_model=True, attention="eager"
        )

    @classmethod
    def tearDownClass(cls):
        cls.t.close()
        cls.tmp.cleanup()

    def test_all_optimizers(self):
        for method in METHODS:
            with self.subTest(method=method):
                c = recipe("qwen3", method, groups=2, update_groups=2, cap=128)
                model, tok, opt = setup(self.args, c, self.t.device)
                engine = Scripted(tok)
                stream = Stream(self.rows, c)
                plan = stream.next_batch()
                stream.generated = len(plan)
                stream.step = 1
                groups = collect(c, plan, 0, 1, 1, 0, len(self.rows), tok, engine)
                self.assertEqual(engine.draws, 16)
                self.assertEqual([g.desc["mix"] for g in groups], ["mixed", "mixed"])
                self.assertEqual(groups[0].trained, 2 if method in ("MRT", "VinePPO") else 8)
                if c["reentry"]:
                    harvest(stream.buffer, plan, groups)
                initial = [p.detach().clone() for p in model.parameters() if p.requires_grad]
                metrics = optimize(stream, model, opt, tok, plan, groups, self.t)
                self.assertEqual(len(metrics), 1)
                self.assertTrue(
                    any(
                        not torch.equal(a, b)
                        for a, b in zip(
                            initial, (p for p in model.parameters() if p.requires_grad), strict=True
                        )
                    )
                )
                m = metrics[0]
                self.assertGreater(m["g_rl_norm"], 0.0)
                if c["screen"] != "none":
                    self.assertGreater(sum(m["screen_pairs"].values()), 0)
                    self.assertGreater(m["g_s_norm"], 0.0)
                    self.assertLessEqual(m["screen_to_rl_ratio"], 0.200001)
                else:
                    self.assertEqual(m["g_s_norm"], 0.0)
                print("Verified optimizer", method, flush=True)

    def test_fifo_resume(self):
        c = recipe("qwen3", "MPO", groups=8)
        rows = self.rows + [dict(r, id=r["id"] + "b") for r in self.rows]
        stream = Stream(rows, c)
        plan = stream.next_batch()
        stream.generated = 8
        stream.step = 1
        _, tok, _ = setup(self.args, c, self.t.device)
        groups = collect(c, plan, 0, 1, 1, 0, len(self.rows), tok, Scripted(tok))
        harvest(stream.buffer, plan, groups)
        self.assertEqual(len(stream.buffer.queue), 8)
        other = Stream(rows, c)
        other.restore(json.loads(json.dumps(stream.state_dict())))
        plan = stream.next_batch()
        self.assertEqual(plan, other.next_batch())
        self.assertEqual([v for r, v in plan], ["clean"] + ["problem"] * 7)
        self.assertEqual(plan[0][0]["id"], rows[0]["id"])

    def test_other_backbones(self):
        from transformers import (
            AutoTokenizer,
            Phi3Config,
            Phi3ForCausalLM,
            Qwen2Config,
            Qwen2ForCausalLM,
        )

        for family, config, cls in [
            ("phi4", Phi3Config, Phi3ForCausalLM),
            ("qwen25", Qwen2Config, Qwen2ForCausalLM),
        ]:
            path = Path(self.tmp.name) / family
            tok = AutoTokenizer.from_pretrained(self.args.model, local_files_only=True)
            settings = config(
                vocab_size=len(tok),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=4096,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=1,
                attention_dropout=0.0,
            )
            cls(settings).save_pretrained(path)
            tok.save_pretrained(path)
            args = SimpleNamespace(
                model=path, resume=None, allow_custom_model=True, attention="eager"
            )
            for method in ("MPO", "GRPO", "DAPO", "MRT", "VinePPO", "SCoRe", "RISE", "CrossQ"):
                with self.subTest(family=family, method=method):
                    cfg = recipe(family, method, groups=2, update_groups=2, cap=128)
                    model, tok, opt = setup(args, cfg, self.t.device)
                    engine = Scripted(tok)
                    stream = Stream(self.rows, cfg)
                    plan = stream.next_batch()
                    stream.generated = len(plan)
                    stream.step = 1
                    groups = collect(cfg, plan, 0, 1, 1, 0, len(self.rows), tok, engine)
                    self.assertEqual(engine.draws, 16)
                    if cfg["reentry"]:
                        harvest(stream.buffer, plan, groups)
                    before = [p.detach().clone() for p in model.parameters() if p.requires_grad]
                    metrics = optimize(stream, model, opt, tok, plan, groups, self.t)
                    self.assertEqual(len(metrics), 1)
                    self.assertTrue(
                        any(
                            not torch.equal(a, b)
                            for a, b in zip(
                                before,
                                (p for p in model.parameters() if p.requires_grad),
                                strict=True,
                            )
                        )
                    )
                    if cfg["screen"] != "none":
                        self.assertGreater(metrics[0]["g_s_norm"], 0.0)
