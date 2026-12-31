"""Create a local random Qwen3, a word tokenizer and synthetic examples for integration tests."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM


def create(root):
    torch.manual_seed(42)
    root.mkdir(parents=True, exist_ok=False)
    words = [
        "<pad>",
        "<eos>",
        "<unk>",
        "A",
        "B",
        "C",
        "D",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "0",
        "+",
        "-",
        "=",
        "x",
        "step",
        ".",
        "First",
        "Now",
        "Then",
        "add",
        "one",
        "two",
        "three",
        "so",
        "we",
        "Problem",
        "Solution",
        ":",
        "work",
        "last",
        r"\boxed{2}",
        r"\boxed{3}",
    ]
    base = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    base.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    base.decoder = decoders.WordPiece(cleanup=False)
    tok = PreTrainedTokenizerFast(
        tokenizer_object=base, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>"
    )
    tok.chat_template = "{% for message in messages %}{{message['role']+' '+message['content']+' '}}{% endfor %}{% if add_generation_prompt %}{{'assistant '}}{% endif %}"
    tok.save_pretrained(root / "model")
    config = Qwen3Config(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=4096,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=1,
        attention_dropout=0.0,
    )
    Qwen3ForCausalLM(config).save_pretrained(root / "model")
    rows = [dict(id=f"toy/{i}", problem=f"1 + 1 = {i} ?", truth="2") for i in range(12)]
    (root / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    panel = [
        dict(
            **x,
            state="First add one .",
            wrong=r"1 + 1 = 3 . \boxed{3}",
            unrelated=r"3 - 2 = 5 . \boxed{5}",
        )
        for x in rows[:2]
    ]
    (root / "triplets.json").write_text(json.dumps(panel))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    create(p.parse_args().output)
