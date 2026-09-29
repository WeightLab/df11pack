# Predictions for gpu_session/run_mingyi_followup.sh

Written 2026-09-29, before the run, committed before it.

A. The binding with torch present: all 9 tests pass, none skipped. The state_dict path
   gives the command's tensor files exactly; a state_dict with a tied (shared) tensor is
   refused with ValueError.
B. ComfyUI with --cache-none, Lumina-Image-2.0, one prompt and seed:
1. Every run executes (the server log shows five "Prompt executed" lines of several
   seconds each, none near 0.1 s).
2. BF16 twice: the same pixels (one setup is deterministic).
3. DF11 twice: the same pixels.
4. BF16 against DF11: the same pixels (as on 2026-09-29 with the cache on).
5. BF16 with another seed: a different image.

## Check, 2026-09-29 (after the run; the predictions above are unchanged)

Files: `followup/SESSION.md`.

A. Wrong as run, right after installing numpy: the state_dict test failed for want of
   numpy (a dependency safetensors needs to write torch tensors, now declared). With it,
   all 9 tests pass; the state_dict path gives the command's tensor files, and shared
   tensors are refused with ValueError.
B. 1-5 right: five prompts executed (13.2-15.1 s each); BF16 twice, DF11 twice and BF16
   against DF11 all give the same pixels; the other seed gives a different image.
