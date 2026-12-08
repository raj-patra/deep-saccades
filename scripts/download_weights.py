"""Download pretrained weights into weights_root and verify SHA256 (stage 0).

First machine: --write-hashes fills configs/backbones.yaml. Second machine: run without it;
every hash must match.
"""

from __future__ import annotations

import argparse
import re
import sys

import timm
from huggingface_hub import hf_hub_download

from ueyes_bb.models.saliency_model import build_model, weights_path
from ueyes_bb.utils.config import CONFIG_DIR, load_config
from ueyes_bb.utils.io import sha256_file


def write_hash(name: str, digest: str) -> None:
    """Set `sha256:` inside the `name:` block of backbones.yaml, keeping comments."""
    path = CONFIG_DIR / "backbones.yaml"
    text = path.read_text("utf-8")
    pattern = re.compile(rf"(^{name}:\n(?:[ \t]+.*\n)*?[ \t]+sha256:)[^\n]*", re.MULTILINE)
    new_text, n = pattern.subn(rf"\1 {digest}", text)
    if n != 1:
        raise ValueError(f"could not locate sha256 for {name} in {path}")
    path.write_text(new_text, "utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-hashes", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    ok = True
    for name, bcfg in cfg["backbones"].items():
        tag = bcfg["tag"]
        if tag not in timm.list_pretrained(tag):
            raise ValueError(f"{tag} is not a timm pretrained tag")
        target = weights_path(cfg, name)
        hf_hub_download(f"timm/{tag}", bcfg["weights_file"], local_dir=target.parent)
        digest = sha256_file(target)
        expected = bcfg["sha256"]
        if args.write_hashes:
            write_hash(name, digest)
            status = "written"
        elif expected is None:
            status = "NO EXPECTED HASH (run with --write-hashes on the first machine)"
            ok = False
        else:
            status = "OK" if digest == expected else f"MISMATCH (expected {expected})"
            ok &= digest == expected
        build_model(cfg, name, pretrained=True, grad_checkpointing=False)
        print(f"{name:14s} {tag:40s} {digest}  {status}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
