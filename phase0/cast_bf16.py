"""Cast the F32, F16 and F64 tensors of a checkpoint to BF16 with torch's
`.to(torch.bfloat16)` (round to nearest, ties to even). df11pack compresses BF16 only,
and some published DF11 releases hold BF16 where their source does not (Krea-2: 174 F32
tensors in Comfy-Org's file, all BF16 in the release); casting first reproduced Krea-2
and Qwen3.5 byte for byte. (That ComfyUI or transformers cast on load is our
explanation, not checked.) Names, metadata and non-float tensors are kept (safetensors
orders the tensors in the output file itself).

    python phase0/cast_bf16.py SRC.safetensors|SRC_DIR OUT_DIR

One output file per input file, same names; the directory's .json files (config, index)
are copied unchanged (an index's total_size then describes the F32 file; df11pack does
not read it). Memory, estimated, not measured: one input file's tensors in BF16 (Krea-2:
12.8 billion weights, about 25.6 GB) plus what safetensors' save_file adds to write them.

Only these dtypes are accepted: F32, F16 and F64 are cast; BF16, BOOL and integer
tensors are kept. Any other dtype (FP8 formats, for instance) stops the cast.
"""
import json, shutil, sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

CAST = (torch.float32, torch.float16, torch.float64)
KEEP = (torch.bfloat16, torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
OUT_DTYPES = {"BF16", "BOOL", "U8", "I8", "I16", "I32", "I64"}   # safetensors names of KEEP


def cast_file(src, dst):
    out, n_cast = {}, 0
    with safe_open(str(src), "pt") as f:
        meta = f.metadata()
        for k in f.keys():  # noqa: SIM118 (safe_open's keys(), not a dict)
            t = f.get_tensor(k)
            if t.dtype in CAST:
                t, n_cast = t.to(torch.bfloat16), n_cast + 1
            elif t.dtype not in KEEP:
                raise SystemExit(f"{src.name}: {k} is {t.dtype}; only {CAST + KEEP} are handled")
            out[k] = t
    save_file(out, str(dst), metadata=meta)
    return len(out), n_cast


def main(src, outdir):
    src, outdir = Path(src), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    files = [src] if src.is_file() else sorted(src.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"no .safetensors in {src}")
    for f in files:
        n, c = cast_file(f, outdir / f.name)
        print(f"{f.name}: {n} tensors, {c} cast to BF16")
    if src.is_dir():                          # config, index: copied unchanged
        for f in src.iterdir():
            if f.suffix == ".json":
                shutil.copy(f, outdir / f.name)
    # Every tensor written must have one of the kept dtypes (an allowlist, read back).
    for f in outdir.glob("*.safetensors"):
        with open(f, "rb") as fh:
            n = int.from_bytes(fh.read(8), "little")
            h = json.loads(fh.read(n))
        bad = [(k, v["dtype"]) for k, v in h.items() if k != "__metadata__" and v["dtype"] not in OUT_DTYPES]
        if bad:
            raise SystemExit(f"{f.name}: dtypes not expected after the cast: {bad[:5]}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
