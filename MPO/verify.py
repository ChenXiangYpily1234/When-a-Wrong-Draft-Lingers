"""Validate file integrity and the released training manifest with Python 3.11."""

import re
from pathlib import Path

from k16_16k.protocol import require, sha
from mpo.config import BACKBONES, METHODS, recipe

ROOT = Path(__file__).resolve().parent


def main():
    manifest = (ROOT / "SHA256SUMS").read_text().splitlines()
    for entry in manifest:
        digest, name = entry.split("  ", 1)
        p = ROOT / name
        require(
            p.resolve().is_relative_to(ROOT) and p.is_file() and sha(p) == digest,
            "Changed file " + name,
        )
    ids = (ROOT / "data/train_ids.txt").read_text().splitlines()
    require(
        len(ids) == len(set(ids)) == 16542 and all(re.fullmatch(r"[0-9a-f]{64}", x) for x in ids),
        "Training ID list changed",
    )
    for family in BACKBONES:
        for method in METHODS:
            cfg = recipe(family, method)
            require(cfg["g"] == 8 and cfg["cap"] == 2048, "Invalid defaults")
    print(
        f"Validated {len(manifest)} files, {len(ids)} ordered training IDs, {len(METHODS)} methods on {len(BACKBONES)} families"
    )


if __name__ == "__main__":
    main()
