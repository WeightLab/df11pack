"""The Qwen2.5-VL byte check ran with the rename rule `^model\\.` -> `model.language_model.`;
the definition now names the prefixes. Both must map the real checkpoint's names the
same way. Rust regex semantics (first match replaced) reproduced with Python's re.

    python phase0/results/multimodal/qwen25vl_rename_equivalence.py
"""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
h = json.loads((ROOT / "phase0/fixtures/real_headers/qwen2.5-vl-mingyi.json").read_text())
names = [n for f in h["source"]["files"].values() for n in f["tensors"]]
OLD = [(r"^model\.", "model.language_model."), (r"^visual\.", "model.visual.")]
NEW = [(r"^model\.(embed_tokens|layers|norm)\.", r"model.language_model.\1."), (r"^visual\.", "model.visual.")]


def apply(rules, n):
    for p, r in rules:
        n = re.sub(p, r, n, count=1)
    return n


diff = [n for n in names if apply(OLD, n) != apply(NEW, n)]
print(f"{len(names)} source names; mapped differently by the two rules: {len(diff)} {diff[:5]}")
# The comparison can fail: a stand-in name in module form is mapped differently.
probe = "model.language_model.layers.0.mlp.up_proj.weight"
print("check: a module-form name maps differently:", apply(OLD, probe) != apply(NEW, probe))
