# Predictions for gpu_session/run_mingyi_checks.sh

Written 2026-09-29, before the run, committed before it.

A. Synthetic fixtures: the official `compress_model` runs on stand-in models for
   qwen3-vl-mingyi, qwen2.5-vl-mingyi, qwen2.5-omni-mingyi and qwen3.5-mingyi, and
   df11pack's output matches it byte for byte for all four (the Rust synthetic test).
   Risk: `make_synthetic.py` builds module names from the patterns; Qwen3.5's patterns
   use character classes (`[1,3][0,2-4,6-8]`), which it may not expand.

B. Byte comparison against mingyi456's releases, whole file (SHA-256) and config.json:
1. Qwen3-VL-8B-Instruct and -Thinking: identical (source names already match).
2. Qwen2.5-VL-7B: identical, with the definition's two renames.
3. Qwen2.5-Omni-7B: identical (F32 tensors outside units kept as F32 on both sides).
4. Qwen3.5-9B with the source cast to BF16 by `phase0/cast_bf16.py` (torch
   `.to(torch.bfloat16)`): identical.
5. Krea-2 cast the same way: identical (the 2026-09-26 reply said the whole checkpoint
   was cast; not yet checked by bytes).

C. ComfyUI with ComfyUI-DFloat11-Extended, Lumina-Image-2.0, same seed and workflow:
6. The two BF16 runs give the same pixels (one setup is deterministic).
7. df11pack's DF11 file loads with `DFloat11ModelLoader` and gives exactly the BF16
   run's pixels.

## Check, 2026-09-29 (after the run; the predictions above are unchanged)

Files and the course of the session: `SESSION.md`.

A. Wrong as committed, right after two fixes. Qwen3.5's character classes broke
   `make_synthetic.py`, as the risk above said. And qwen2.5-vl-mingyi as committed would
   not have matched: its rename `^model\.` renames the stand-in's
   `model.language_model.*` a second time; the rule was narrowed to three prefixes. After
   both fixes df11pack matches the official output for all four (the Rust synthetic test).
B. The model files: all right. Qwen3-VL-8B-Instruct and -Thinking (794 tensors each),
   Qwen2.5-VL-7B (747), Qwen2.5-Omni-7B (2,403), Qwen3.5-9B cast to BF16 (772) and Krea-2
   cast to BF16 (379): every tensor and the whole file identical (SHA-256). config.json:
   prediction wrong (predicted identical). Two differences: every release's has CRLF
   line endings, and df11pack wrote the source's `model_type` too (a df11pack bug, fixed
   the same day). After the fix each is identical to df11pack's once CRs are removed
   (`config_json_check.txt`; this check first said "only line endings", which was
   wrong: see `SESSION.md`).
C. 6. Not tested: the second BF16 run was served from ComfyUI's cache
   (`comfyui_server.log`: executed in 0.11 s, against 13.56 s and 9.71 s). 7. Right: df11pack's file loads with `DFloat11ModelLoader`
   and gives exactly the BF16 run's pixels (768 x 768, 0 differ).
