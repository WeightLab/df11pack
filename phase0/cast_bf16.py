"""Cast every floating-point tensor of a checkpoint to BF16, as ComfyUI and transformers
do when they load a model in BF16 (torch's `.to(torch.bfloat16)`: round to nearest,
ties to even). df11pack compresses BF16 only, and some published DF11 releases were made
from a checkpoint cast this way on load (Krea-2: 174 F32 tensors in Comfy-Org's file,
all BF16 in the release). Names, metadata and non-float tensors are kept (safetensors
orders the tensors in the output file itself).

    python phase0/cast_bf16.py SRC.safetensors|SRC_DIR OUT_DIR

One output file per input file, same names. Memory: one input file's tensors in BF16
at a time (Krea-2: 12.8 billion weights, about 25.6 GB), plus one tensor in F32.
"""
import json, shutil, sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FLOAT = (torch.float32, torch.float16, torch.float64)


def cast_file(src, dst):
    out, n_cast = {}, 0
    with safe_open(str(src), "pt") as f:
        meta = f.metadata()
        for k in f.keys():  # noqa: SIM118 (safe_open's keys(), not a dict)
            t = f.get_tensor(k)
            if t.dtype in FLOAT:
                t, n_cast = t.to(torch.bfloat16), n_cast + 1
            out[k] = t
    save_file(out, str(dst), metadata=meta)
    return len(out), n_cast


def main(src, outdir):
    src, outdir = Path(src), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    files = [src] if src.is_file() else sorted(src.glob("*.safetensors"))
    assert files, f"no .safetensors in {src}"
    for f in files:
        n, c = cast_file(f, outdir / f.name)
        print(f"{f.name}: {n} tensors, {c} cast to BF16")
    if src.is_dir():                          # config, index: copied unchanged
        for f in src.iterdir():
            if f.suffix == ".json":
                shutil.copy(f, outdir / f.name)
    # Safety: every tensor now BF16 or integer.
    for f in outdir.glob("*.safetensors"):
        with open(f, "rb") as fh:
            n = int.from_bytes(fh.read(8), "little")
            h = json.loads(fh.read(n))
        bad = [k for k, v in h.items() if k != "__metadata__" and v["dtype"] in ("F32", "F16", "F64")]
        assert not bad, f"{f.name}: still not BF16: {bad[:5]}"


if __name__ == "__main__":
    main(*sys.argv[1:3])
