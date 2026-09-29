"""df11pack from Python: the same compressor as the `df11pack` command, as a function.

    import df11pack
    # a built-in definition, by name (df11pack.architectures() lists them)
    df11pack.compress("lumina_2_model_bf16.safetensors", "out/", arch="lumina2-comfyui")
    # or a pattern_dict passed at call time (the definition is built from it)
    df11pack.compress("model.safetensors", "out/", pattern_dict=PD, layout="comfyui-native")
    # or tensors already in memory (e.g. a merged model): written to a temporary
    # safetensors file first, then compressed
    df11pack.compress_state_dict(state_dict, "out/", pattern_dict=PD, layout="comfyui-native")

The same encoder and defaults as the command (compat LUTs, the DFloat11 index, no extra
metadata); tests/test_binding.py checks that the output equals the command's on a small
synthetic Qwen3 model. Each call returns a dict with the units compressed, the byte
counts and the files written.
"""
import json
import os
import tempfile

from . import _df11pack

__all__ = ["compress", "compress_state_dict", "architectures", "definition"]

LAYOUTS = ("transformers", "diffusers", "diffusers-single", "comfyui-native")


def _definitions():
    """name -> TOML text: the built-in ones, with any in DF11PACK_ARCH_DIR added or
    overriding by name, as the command does."""
    defs = dict(_df11pack.builtin_definitions())
    d = os.environ.get("DF11PACK_ARCH_DIR")
    if d:
        for f in sorted(os.listdir(d)):
            if f.endswith(".toml"):
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    defs[f[:-5]] = fh.read()
    return defs


def architectures():
    """Names of the available definitions (built in, plus DF11PACK_ARCH_DIR)."""
    return sorted(_definitions())


def definition(pattern_dict, layout, name="python", format_version="0.5.0",
               source="pattern_dict passed at call time", file=None, keys=None):
    """A definition (JSON text) from a pattern_dict, as the official compressor takes it:
    `{module regex: [attribute, ...]}`, in order; `[]` for a module that is one tensor.
    `keys`: optional name rules, as in a TOML definition's `[keys]`
    ({"strip_prefix": [...], "drop": [...], "rename": [{"pattern", "replacement"}]})."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout {layout!r}: one of {', '.join(LAYOUTS)}")
    if not isinstance(pattern_dict, dict):
        raise TypeError("pattern_dict: a dict {module regex: [attributes]}")
    if not pattern_dict:
        raise ValueError("pattern_dict is empty")
    units = []
    for pattern, attrs in pattern_dict.items():
        # Accept exactly a str key and a list or tuple of str; anything else is refused.
        if not isinstance(pattern, str) or not isinstance(attrs, (list, tuple)) \
                or not all(isinstance(a, str) for a in attrs):
            raise TypeError(f"pattern_dict entry {pattern!r}: {attrs!r} "
                            "(a regex string mapped to a list of attribute names)")
        attrs = list(attrs)
        units.append({"pattern": pattern, "attrs": attrs})
    d = {"name": name, "layout": layout, "format_version": format_version,
         "threads_per_block": [512], "bytes_per_thread": 8, "source": source, "unit": units}
    if file is not None:
        d["file"] = file
    if keys:
        d["keys"] = keys
    return json.dumps(d)


def _options(ram):
    """A size as the command's --ram takes it: bytes, or an integer with K, M or G."""
    if ram is None or (isinstance(ram, int) and not isinstance(ram, bool)):
        return ram
    s = str(ram).strip()
    mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}.get(s[-1:].upper(), 1)
    num = s[:-1] if mult > 1 else s
    if not num.strip().isdigit():
        raise ValueError(f"ram {ram!r}: an integer with K, M or G, e.g. 512M or 4G")
    return int(num) * mult


def compress(source, out, arch=None, *, pattern_dict=None, layout=None, name="python",
             format_version="0.5.0", file=None, keys=None, safe=False, ram=None, workers=None):
    """Compress `source` (a .safetensors file or a directory of them) into the directory
    `out`. Give either `arch` (a built-in name or a path to a .toml definition) or
    `pattern_dict` and `layout` (see `definition`). `safe=True` decodes every unit and
    checks it against the source before writing it. `ram`: memory budget ("16G" or
    bytes); `workers`: worker count. Raises TypeError for an argument of the wrong type,
    ValueError for a bad definition, option or input."""
    if (arch is None) == (pattern_dict is None):
        raise ValueError("give either arch or pattern_dict (with layout)")
    if arch is not None:
        extra = [k for k, v in (("layout", layout), ("file", file), ("keys", keys)) if v is not None]
        extra += [k for k, v, d in (("name", name, "python"), ("format_version", format_version, "0.5.0"))
                  if v != d]
        if extra:
            raise ValueError(f"{', '.join(extra)}: only with pattern_dict (arch has its own)")
        if str(arch).endswith(".toml"):
            with open(arch, encoding="utf-8") as f:
                text = f.read()
        else:
            defs = _definitions()
            if arch not in defs:
                raise ValueError(f"no definition {arch!r}; df11pack.architectures() lists them")
            text = defs[arch]
        return _df11pack.compress(os.fspath(source), os.fspath(out), text, False,
                                  safe, _options(ram), workers)
    if layout is None:
        raise ValueError("pattern_dict needs layout")
    text = definition(pattern_dict, layout, name, format_version, file=file, keys=keys)
    return _df11pack.compress(os.fspath(source), os.fspath(out), text, True,
                              safe, _options(ram), workers)


def compress_state_dict(state_dict, out, *, tmp_dir=None, **kwargs):
    """Compress tensors held in memory (a dict of name -> torch.Tensor, e.g. a merged
    model's state_dict): they are written to a temporary safetensors file in `tmp_dir`
    (default: the parent of `out`), compressed as `compress` does, and the file is
    removed. Needs torch, safetensors and numpy (safetensors writes through it), and free
    disk space for the BF16 tensors.
    The names must be the ones the definition expects. Tensors that share memory (tied
    weights) are refused: drop the duplicate first, as save_pretrained does."""
    from safetensors.torch import save_file
    seen = {}
    for k, v in state_dict.items():
        key = (v.untyped_storage().data_ptr(), v.storage_offset(), tuple(v.shape))
        if v.numel() and key in seen:
            raise ValueError(f"{k} shares memory with {seen[key]}: keep one of them "
                             "(a tied weight is stored once)")
        seen[key] = k
    out = os.fspath(out)
    tmp_dir = tmp_dir or os.path.dirname(os.path.abspath(out)) or "."
    os.makedirs(tmp_dir, exist_ok=True)
    fd, path = tempfile.mkstemp(suffix=".safetensors", dir=tmp_dir)
    os.close(fd)
    try:
        try:
            save_file({k: v.contiguous() for k, v in state_dict.items()}, path)
        except RuntimeError as e:          # e.g. tensors that overlap in memory
            raise ValueError(f"could not write the state_dict: {e}") from e
        return compress(path, out, **kwargs)
    finally:
        os.remove(path)
