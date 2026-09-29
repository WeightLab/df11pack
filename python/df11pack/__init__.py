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
import re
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
    ({"strip_prefix": [...], "drop": [...], "rename": [{"pattern", "replacement"}]});
    patterns and replacements use Rust's regex syntax (a group is `${1}`, not `\\1`)."""
    for arg, val in (("layout", layout), ("name", name), ("format_version", format_version),
                     ("source", source)):
        if not isinstance(val, str):
            raise TypeError(f"{arg}: a string, got {type(val).__name__}")
    if file is not None and not isinstance(file, str):
        raise TypeError(f"file: a string, got {type(file).__name__}")
    if keys is not None and not isinstance(keys, dict):
        raise TypeError(f"keys: a dict, got {type(keys).__name__}")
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
    if keys is not None:
        d["keys"] = keys
    return json.dumps(d)


_U64 = (1 << 64) - 1


def _ram_bytes(ram):
    """A size as the command's --ram takes it: bytes (int), or a string of ASCII digits
    with an optional K, M or G (binary units). None: the default budget."""
    if ram is None:
        return None
    if isinstance(ram, bool) or not isinstance(ram, (int, str)):
        raise TypeError(f"ram: an int or a string such as '4G', got {type(ram).__name__}")
    if isinstance(ram, int):
        n = ram
    else:
        m = re.fullmatch(r"\s*([0-9]+)\s*([KkMmGg]?)\s*", ram)
        if not m:
            raise ValueError(f"ram {ram!r}: an integer with K, M or G, e.g. 512M or 4G")
        n = int(m.group(1)) << {"": 0, "K": 10, "M": 20, "G": 30}[m.group(2).upper()]
    if not 0 < n <= _U64:
        raise ValueError(f"ram {ram!r}: out of range")
    return n


def _workers(workers):
    if workers is None:
        return None
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise TypeError(f"workers: an int, got {type(workers).__name__}")
    if workers < 1:
        raise ValueError(f"workers {workers}: at least 1")
    return workers


def compress(source, out, arch=None, *, pattern_dict=None, layout=None, name=None,
             format_version=None, file=None, keys=None, safe=False, ram=None, workers=None):
    """Compress `source` (a .safetensors file or a directory of them) into the directory
    `out`. Give either `arch` (a built-in name or a path to a .toml definition) or
    `pattern_dict` and `layout` (see `definition`). `safe=True` decodes every unit and
    checks it against the source before writing it. `ram`: memory budget ("16G" or
    bytes); `workers`: worker count. Raises TypeError for an argument of the wrong type,
    ValueError for a bad definition, option or input, OSError when a file cannot be read
    or written. The call runs to the end once started (Ctrl-C is seen when it returns)."""
    if (arch is None) == (pattern_dict is None):
        raise ValueError("give either arch or pattern_dict (with layout)")
    if not isinstance(safe, bool):
        raise TypeError(f"safe: a bool, got {type(safe).__name__}")
    ram_bytes, n_workers = _ram_bytes(ram), _workers(workers)
    if arch is not None:
        extra = [k for k, v in (("layout", layout), ("file", file), ("keys", keys), ("name", name),
                                ("format_version", format_version)) if v is not None]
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
                                  safe, ram_bytes, n_workers)
    if layout is None:
        raise ValueError("pattern_dict needs layout")
    text = definition(pattern_dict, layout, "python" if name is None else name,
                      "0.5.0" if format_version is None else format_version, file=file, keys=keys)
    return _df11pack.compress(os.fspath(source), os.fspath(out), text, True,
                              safe, ram_bytes, n_workers)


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
    tmp_dir = tmp_dir or os.path.dirname(os.path.abspath(out))
    os.makedirs(tmp_dir, exist_ok=True)
    tensors = {k: v.contiguous() for k, v in state_dict.items()}
    fd, path = tempfile.mkstemp(suffix=".safetensors", dir=tmp_dir)
    os.close(fd)
    try:
        try:
            save_file(tensors, path)
        except RuntimeError as e:          # safetensors refuses tensors that overlap in memory
            raise ValueError(f"could not write the state_dict: {e}") from e
        return compress(path, out, **kwargs)
    finally:
        os.remove(path)
