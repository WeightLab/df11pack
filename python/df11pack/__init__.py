"""df11pack from Python: the same compressor as the `df11pack` command, as a function.

    import df11pack
    # a built-in definition, by name (df11pack.architectures() lists them)
    df11pack.compress("lumina_2_model_bf16.safetensors", "out/", arch="lumina2-comfyui")
    # or a pattern_dict passed at call time (the definition is built from it)
    df11pack.compress("model.safetensors", "out/", pattern_dict=PD, layout="comfyui-native")
    # or tensors already in memory (e.g. a merged model): written to a temporary
    # safetensors file first, then compressed
    df11pack.compress_state_dict(state_dict, "out/", pattern_dict=PD, layout="comfyui-native")

The output is the same as the command's for the same definition and source: compat
LUTs, the DFloat11 index, no extra metadata. Each call returns a dict with the units
compressed, the byte counts and the files written.
"""
import json
import os
import tempfile

from . import _df11pack

__all__ = ["compress", "compress_state_dict", "architectures", "definition"]

LAYOUTS = ("transformers", "diffusers", "diffusers-single", "comfyui-native")


def architectures():
    """Names of the built-in definitions."""
    return [n for n, _ in _df11pack.builtin_definitions()]


def definition(pattern_dict, layout, name="python", format_version="0.5.0",
               source="pattern_dict passed at call time", file=None, keys=None):
    """A definition (JSON text) from a pattern_dict, as the official compressor takes it:
    `{module regex: [attribute, ...]}`, in order; `[]` for a module that is one tensor.
    `keys`: optional name rules, as in a TOML definition's `[keys]`
    ({"strip_prefix": [...], "drop": [...], "rename": [{"pattern", "replacement"}]})."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout {layout!r}: one of {', '.join(LAYOUTS)}")
    if not isinstance(pattern_dict, dict) or not pattern_dict:
        raise ValueError("pattern_dict: a non-empty dict {module regex: [attributes]}")
    units = []
    for pattern, attrs in pattern_dict.items():
        attrs = list(attrs)
        if not isinstance(pattern, str) or not all(isinstance(a, str) for a in attrs):
            raise ValueError(f"pattern_dict entry {pattern!r}: {attrs!r}")
        units.append({"pattern": pattern, "attrs": attrs})
    d = {"name": name, "layout": layout, "format_version": format_version,
         "threads_per_block": [512], "bytes_per_thread": 8, "source": source, "unit": units}
    if file is not None:
        d["file"] = file
    if keys:
        d["keys"] = keys
    return json.dumps(d)


def _options(ram):
    if ram is None or isinstance(ram, int):
        return ram
    s = str(ram).strip().upper()
    for suffix, mult in (("G", 1 << 30), ("M", 1 << 20), ("K", 1 << 10)):
        if s.endswith(suffix):
            return int(float(s[:-1]) * mult)
    return int(s)


def compress(source, out, arch=None, *, pattern_dict=None, layout=None, name="python",
             format_version="0.5.0", file=None, keys=None, safe=False, ram=None, workers=None):
    """Compress `source` (a .safetensors file or a directory of them) into the directory
    `out`. Give either `arch` (a built-in name or a path to a .toml definition) or
    `pattern_dict` and `layout` (see `definition`). `safe=True` decodes every unit and
    checks it against the source before writing it. `ram`: memory budget ("16G" or
    bytes); `workers`: worker count. Raises ValueError on a bad definition or input."""
    if (arch is None) == (pattern_dict is None):
        raise ValueError("give either arch or pattern_dict (with layout)")
    if arch is not None:
        if str(arch).endswith(".toml"):
            with open(arch, encoding="utf-8") as f:
                text = f.read()
        else:
            builtin = dict(_df11pack.builtin_definitions())
            if arch not in builtin:
                raise ValueError(f"no built-in definition {arch!r}; df11pack.architectures() lists them")
            text = builtin[arch]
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
    removed. Needs torch and safetensors, and free disk space for the BF16 tensors.
    The names must be the ones the definition expects."""
    from safetensors.torch import save_file
    out = os.fspath(out)
    tmp_dir = tmp_dir or os.path.dirname(os.path.abspath(out)) or "."
    os.makedirs(tmp_dir, exist_ok=True)
    fd, path = tempfile.mkstemp(suffix=".safetensors", dir=tmp_dir)
    os.close(fd)
    try:
        save_file({k: v.contiguous() for k, v in state_dict.items()}, path)
        return compress(path, out, **kwargs)
    finally:
        os.remove(path)
