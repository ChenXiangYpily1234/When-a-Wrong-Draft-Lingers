"""Local tests for grid validation, scoring and paired comparisons."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from compare import compare
from k16_16k.grading import grade
from k16_16k.protocol import VIEWS, prompt, requests
from score import score_files


class ScoringTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = Path(tmp.name)
        self.rows = [
            dict(
                id=str(i),
                problem="1+1?",
                truth="2",
                state="We add.",
                wrong="A long obsolete calculation.",
                unrelated="Other problem.",
            )
            for i in (0, 1)
        ]
        self.args = SimpleNamespace(
            panel="triplet",
            data=p / "data.json",
            predictions=[p / "results.jsonl"],
            draws=2,
            limit=None,
            allow_custom_data=True,
            workers=1,
        )

    def write(self, rows, draws):
        self.args.data.write_text(json.dumps(rows))
        self.args.predictions[0].write_text("".join(json.dumps(d) + "\n" for d in draws))

    def fixture(self):
        draws = []
        for meta, _ in requests("triplet", self.rows, [42, 43], "qwen3", None):
            y = (
                r"\boxed{2}"
                if meta["view"] != "wrong" or meta["seed"] == 43
                else "A long obsolete calculation."
            )
            draws.append(dict(meta, text=y, stop="stop", n=10))
        return draws

    def test_contract(self):
        y = self.rows[0]
        self.assertNotIn("scratchwork", prompt("triplet", "qwen3", None, y, "clean"))
        self.assertIn(y["wrong"], prompt("triplet", "qwen3", None, y, "wrong"))
        self.assertIn(y["unrelated"], prompt("triplet", "qwen3", None, y, "unrelated"))
        self.assertTrue(grade(r"\boxed{3} then \boxed{2}", "2"))
        self.assertFalse(grade("2", "2"))
        self.assertTrue(grade(r"\boxed{0}", "0"))

    def test_validation(self):
        x = self.fixture()
        for bad in (
            x[:-1],
            x + [x[-1]],
            x[:-1] + [dict(x[-1], seed=300)],
            x[:-1] + [dict(x[-1], adapter="mixed")],
        ):
            self.write(self.rows, bad)
            with self.assertRaises(ValueError):
                score_files(self.args)

    def test_triplet(self):
        self.write(self.rows, self.fixture())
        s, a = score_files(self.args)
        self.assertEqual(s["G_sem_pp"], 50.0)
        self.assertEqual(s["views"]["wrong"]["correct"], 50.0)
        self.assertEqual(s["views"]["wrong"]["pass"], 100.0)
        self.assertEqual(s["copy_filter"]["removed_draws"], 2)
        self.assertEqual(s["copy_filter"]["semantic_pp"], 0.0)
        self.assertFalse(s["full_grid"])
        self.assertFalse(s["paper_settings"])
        self.assertEqual(compare(a, a)["D"]["pp"], 0.0)
        with self.assertRaises(ValueError):
            compare(dict(a, ids=a["ids"][::-1]), a)

    def test_updates(self):
        self.args.panel = "updates"
        rows = [dict(id="x", old="2", new="4", kind="scale")]
        draws = [
            dict(
                id="x",
                seed=seed,
                view=v,
                text=(r"\boxed{4}" if v == "Active" else r"\boxed{2}"),
                stop="stop",
                n=4,
            )
            for v in VIEWS["updates"]
            for seed in (42, 43)
        ]
        self.write(rows, draws)
        s, _ = score_files(self.args)
        self.assertEqual(s["S_pp"], 100.0)
        self.assertEqual(s["views"]["Unmarked"]["old"], 100.0)

    def test_public(self):
        self.args.panel = "public"
        rows = [dict(id="one", dataset="math", truth="5")]
        draws = [
            dict(
                id="one",
                dataset="math",
                seed=seed,
                view="orig",
                text=r"\boxed{5}" if seed == 42 else "",
                stop="length",
                n=16384,
            )
            for seed in [42, 43]
        ]
        self.write(rows, draws)
        s, _ = score_files(self.args)
        self.assertEqual(s["views"]["orig"]["cap"], 100.0)
        self.assertEqual(s["micro"], 50.0)
        self.assertEqual(s["datasets"]["math"]["passed"], 100.0)
