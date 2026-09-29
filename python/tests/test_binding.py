"""The binding must write exactly what the `df11pack` command writes.

Reference: the command-line binary built from the same repository
(target/release/df11pack, or DF11PACK_BIN). It uses the same encoder, so these tests
check the binding's wiring (definitions, options, files); the encoder itself is checked
against the official compressor's output by the Rust tests. A small random BF16 model with Qwen3's
layer names is compressed three ways -- the command with the built-in qwen3-4b
definition, the binding with the same name, the binding with that definition's
pattern_dict -- and every output file must be byte-identical. A pattern_dict in
another order must change the bytes (the dict is really used), and a bad one must be
refused. The state_dict path needs torch; without it that test prints SKIP.

    python -m unittest discover -s python/tests -v    (from the repository root)
"""
import hashlib, json, os, random, shutil, struct, subprocess, tempfile, unittest
from pathlib import Path

import df11pack

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("DF11PACK_BIN", ROOT / "target/release/df11pack"))
H = 128
ATTRS = [("self_attn.q_proj", (H, H)), ("self_attn.k_proj", (H // 2, H)),
         ("self_attn.v_proj", (H // 2, H)), ("self_attn.o_proj", (H, H)),
         ("mlp.gate_proj", (3 * H, H)), ("mlp.up_proj", (3 * H, H)), ("mlp.down_proj", (H, 3 * H))]


def bf16_bytes(n, rng):
    # Normal-ish weights, rounded to BF16 by truncating float32 (any BF16 values do).
    return b"".join(struct.pack("<f", rng.gauss(0, 0.02))[2:] for _ in range(n))


def write_model(path, layers=2, seed=0):
    rng = random.Random(seed)
    tensors = {}
    for i in range(layers):
        for a, shape in ATTRS:
            tensors[f"model.layers.{i}.{a}.weight"] = (shape, bf16_bytes(shape[0] * shape[1], rng))
        tensors[f"model.layers.{i}.input_layernorm.weight"] = ((H,), bf16_bytes(H, rng))
    tensors["model.norm.weight"] = ((H,), bf16_bytes(H, rng))
    header, off, blobs = {}, 0, []
    for k, (shape, b) in tensors.items():
        header[k] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    (path / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}))


def digests(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(d).iterdir())}


# The built-in qwen3-4b definition exactly: its pattern (dots unescaped, as in the
# official release) and format version, which config.json records.
QWEN3_4B = {r"model.layers.\d+": [a for a, _ in ATTRS]}
V = "0.2.0"


class Binding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert BIN.exists(), f"{BIN}: build the command first (cargo build --release)"
        cls.tmp = Path(tempfile.mkdtemp())
        write_model(cls.tmp / "src")
        subprocess.run([str(BIN), "compress", str(cls.tmp / "src"), "--arch", "qwen3-4b",
                        "-o", str(cls.tmp / "cli")], check=True, capture_output=True)
        cls.want = digests(cls.tmp / "cli")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_builtin_name_matches_the_command(self):
        r = df11pack.compress(self.tmp / "src", self.tmp / "by_name", arch="qwen3-4b")
        self.assertEqual(r["units"], 2)
        self.assertEqual(digests(self.tmp / "by_name"), self.want)

    def test_pattern_dict_matches_the_command(self):
        df11pack.compress(self.tmp / "src", self.tmp / "by_dict", pattern_dict=QWEN3_4B,
                          layout="transformers", format_version=V)
        self.assertEqual(digests(self.tmp / "by_dict"), self.want)

    def test_the_pattern_dict_is_used(self):
        swapped = {r"model.layers.\d+": [a for a, _ in reversed(ATTRS)]}
        df11pack.compress(self.tmp / "src", self.tmp / "swapped", pattern_dict=swapped,
                          layout="transformers", format_version=V)
        got = digests(self.tmp / "swapped")
        self.assertNotEqual(got["model_layers_0.safetensors"], self.want["model_layers_0.safetensors"])

    def test_safe_mode_verifies_every_unit(self):
        r = df11pack.compress(self.tmp / "src", self.tmp / "safe", arch="qwen3-4b", safe=True)
        self.assertEqual(sorted(r["verified"]), ["model.layers.0", "model.layers.1"])
        self.assertEqual(digests(self.tmp / "safe"), self.want)

    def test_bad_input_is_refused(self):
        src, x = self.tmp / "src", self.tmp / "x"
        with self.assertRaisesRegex(ValueError, "layout 'nope'"):
            df11pack.compress(src, x, pattern_dict=QWEN3_4B, layout="nope")
        with self.assertRaisesRegex(ValueError, "no definition 'no-such-model'"):
            df11pack.compress(src, x, arch="no-such-model")
        with self.assertRaisesRegex(ValueError, "matched no modules"):   # its only attribute is not in the model
            df11pack.compress(src, x, layout="transformers",
                              pattern_dict={r"model\.layers\.\d+": ["self_attn.nope"]})
        with self.assertRaisesRegex(ValueError, "either arch or pattern_dict"):
            df11pack.compress(src, x)
        with self.assertRaisesRegex(ValueError, "pattern_dict is empty"):
            df11pack.compress(src, x, pattern_dict={}, layout="transformers")
        with self.assertRaisesRegex(ValueError, r"\$\{1\}"):          # Python's \1 in a rename
            df11pack.compress(src, x, pattern_dict=QWEN3_4B, layout="transformers",
                              keys={"rename": [{"pattern": r"^model\.(layers)\.", "replacement": r"m.\1."}]})
        with self.assertRaises(OSError):                             # a file that is not there
            df11pack.compress(self.tmp / "missing.safetensors", x, arch="qwen3-4b")

    def test_options_are_checked(self):
        src, x = self.tmp / "src", self.tmp / "x"
        with self.assertRaisesRegex(TypeError, "list of attribute names"):   # attributes as a string
            df11pack.compress(src, x, layout="transformers",
                              pattern_dict={r"model.layers.\d+": "self_attn.q_proj"})
        for kw in ({"keys": []}, {"keys": "x"}, {"file": 5}, {"name": 3}):
            with self.assertRaises(TypeError, msg=str(kw)):
                df11pack.compress(src, x, pattern_dict=QWEN3_4B, layout="transformers", **kw)
        for kw in ({"layout": "transformers"}, {"name": "python"}, {"format_version": "0.5.0"}):
            with self.assertRaisesRegex(ValueError, "only with pattern_dict", msg=str(kw)):
                df11pack.compress(src, x, arch="qwen3-4b", **kw)
        with self.assertRaisesRegex(ValueError, "at least 1"):
            df11pack.compress(src, x, arch="qwen3-4b", workers=0)
        with self.assertRaises(TypeError):
            df11pack.compress(src, x, arch="qwen3-4b", safe="yes")
        r = df11pack.compress(src, self.tmp / "ram", arch="qwen3-4b", ram="512M", workers=1)
        self.assertEqual(r["units"], 2)
        self.assertEqual(digests(self.tmp / "ram"), self.want)

    def test_ram_sizes_parse_as_the_command(self):
        rb = df11pack._ram_bytes
        self.assertEqual(rb("512M"), 512 << 20)
        self.assertEqual(rb("4G"), 4 << 30)
        self.assertEqual(rb("7k"), 7 << 10)
        self.assertEqual(rb(1000), 1000)
        self.assertIsNone(rb(None))
        for bad in ("1.5G", "G", "", "-1", "\u0661\u0662M", "4T"):     # the command rejects these
            with self.assertRaises(ValueError, msg=bad):
                rb(bad)
        for bad in (-1, 0, 1 << 64, "99999999999G"):
            with self.assertRaisesRegex(ValueError, "out of range", msg=str(bad)):
                rb(bad)
        with self.assertRaises(TypeError):
            rb(True)

    def test_arch_dir_adds_definitions(self):
        d = self.tmp / "defs"
        d.mkdir(exist_ok=True)
        text = dict(df11pack._df11pack.builtin_definitions())["qwen3-4b"]
        (d / "mine.toml").write_text(text.replace('name = "qwen3-4b"', 'name = "mine"'))
        old = os.environ.get("DF11PACK_ARCH_DIR")
        os.environ["DF11PACK_ARCH_DIR"] = str(d)
        try:
            self.assertIn("mine", df11pack.architectures())
            df11pack.compress(self.tmp / "src", self.tmp / "mine", arch="mine")
        finally:
            if old is None:
                del os.environ["DF11PACK_ARCH_DIR"]
            else:
                os.environ["DF11PACK_ARCH_DIR"] = old
        self.assertEqual(digests(self.tmp / "mine"), self.want)

    def test_shared_tensors_are_refused(self):
        try:
            import torch
        except ImportError as e:
            self.skipTest(f"needs torch: {e}")
        w = torch.zeros(4, 4, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "shares memory with"):
            df11pack.compress_state_dict({"a.weight": w, "b.weight": w}, self.tmp / "tied",
                                         pattern_dict={"a": []}, layout="transformers")

    def test_state_dict_matches_the_command(self):
        try:
            import torch
            from safetensors.torch import load_file
        except ImportError as e:
            self.skipTest(f"needs torch and safetensors: {e}")
        sd = load_file(str(self.tmp / "src/model.safetensors"))
        self.assertTrue(all(v.dtype == torch.bfloat16 for v in sd.values()))
        # A state_dict has no config.json, so compare the tensor files only.
        df11pack.compress_state_dict(sd, self.tmp / "by_sd", pattern_dict=QWEN3_4B,
                                     layout="transformers", format_version=V)
        got = digests(self.tmp / "by_sd")
        for f, h in self.want.items():
            if f.endswith(".safetensors"):
                self.assertEqual(got[f], h, f)
        leftovers = [p for p in self.tmp.iterdir() if p.suffix == ".safetensors"]
        self.assertEqual(leftovers, [], "the temporary file must be removed")


if __name__ == "__main__":
    unittest.main()
