# Session: checks promised to mingyi456, 2026-09-29

RunPod Secure Cloud NVIDIA A40 48 GB, driver 595.91.07, Intel Xeon Gold 6342 (96 CPUs),
503 GiB RAM (`free -g`), 300 GB disk, image runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404.
Rented 11:43:53 UTC at $0.49/h, deleted 12:25:47 after every file was fetched (42 minutes;
balance 8.22 before, 7.86 after: $0.36 by balance; 42 min x $0.49/h = $0.34, estimated;
billing may lag). Image, disk, price and balances are transcribed from the RunPod command
output of the session (no data file; weaker evidence). The commit hash on the pod came
from a `COMMIT` file written when the code was copied there, not from git. Script: `gpu_session/run_mingyi_checks.sh`, at
df11pack 8230e5c, the commit that added the predictions (`PREDICTIONS.md`) before the
run. df11pack built from that commit on the pod (rustc 1.98.1; the per-release `*.txt`
headers show an empty hash because the pod copy had no `.git`; the hash is in `session.log`). Python: `pip_freeze_phase0.txt` (torch 2.9.1, transformers 5.17.0, dfloat11
0.5.0; used for the fixtures and the BF16 cast), `pip_freeze_comfyui.txt` (ComfyUI's
requirements pulled torch 2.14.0; transformers pinned to 4.57.6 because dfloat11 0.5.0
does not import on 5.x). Log: `session.log`, `console.log`; GPU: `gpu_monitor.csv`.

What happened, in order:

1. Synthetic fixtures (official `compress_model` on stand-in models): made for
   qwen3-vl-mingyi, qwen2.5-vl-mingyi and qwen2.5-omni-mingyi. For qwen3.5-mingyi
   `make_synthetic.py` failed: it expanded the character class `[0,2-4,6-8]` character by
   character (`layers.1-`). Fixed (a class now expands to the name characters it
   matches; `?` makes the previous token optional) and run on the pod at the end.
   Before that fix, the qwen2.5-vl definition's rename `^model\.` was also changed to
   name its three prefixes (`^model\.(embed_tokens|layers|norm)\.`): the stand-in
   models already use the module names, which the old rule would have renamed a second
   time. The real checkpoint maps the same way under both rules (0 of its 729 names
   differ: `qwen25vl_rename_equivalence.txt`, from the script beside it).
2. Byte comparison against the releases (`qwen*.txt`, `../comfyui/krea2.txt`): every
   model file identical, SHA-256 included. Each multimodal record ends in
   `CHECK: FAILED` because `config.json` differed. Two causes, found afterwards: the
   releases' files have Windows line endings (CRLF), and df11pack wrote the source's
   `model_type`, which the official single-file output never has. The first check made
   afterwards missed the second cause (it used the stand-in, which has no source config);
   a review found it. Fixed in df11pack; with the real source configs, each release's
   `config.json` now equals df11pack's except for CRLF (`config_json_check.txt`; before
   the fix: `config_json_check_before_fix.txt`). The `*.txt` headers say "GB RAM" for
   `free -g`, which is GiB (the script now says GiB).
3. ComfyUI a7169322 with ComfyUI-DFloat11-Extended 414506d
   (`comfyui_load_test_lumina2.json`, `comfyui_server.log`, the three PNGs): df11pack's
   Lumina-Image-2.0 DF11 file (SHA-256 cf33f6d2..., the same as mingyi456's release)
   loaded with `DFloat11ModelLoader` and gave exactly the BF16 model's image. The
   second BF16 run, meant as a determinism control, was served from ComfyUI's cache
   (server log: "Prompt executed in 0.11 seconds", against 13.56 s and 9.71 s), so it
   shows nothing about determinism. The DF11 run did execute (another loader node).
   Rerun with the cache off, a real control: `followup/SESSION.md`.
