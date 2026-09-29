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
