# Final rerun, 2026-09-29

RunPod Secure Cloud NVIDIA A40 48 GB, driver 580.159.03, image
runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404. Rented 14:08:08 UTC at $0.49/h,
deleted 14:16:02 after every file was fetched (8 minutes; balance 7.79 before, 7.74
after: $0.05 by balance, estimated $0.06 from rate x time; transcribed from the RunPod
command output). `RUN=final bash gpu_session/run_mingyi_followup.sh` at df11pack
5da49da (predictions `../PREDICTIONS_final.md`, committed in that commit before the
run; the code after the three reviews). The commit hash on the pod came from a `COMMIT`
file written when the code was copied there. Log: `session.log`, `console.log`.

1. The binding with torch 2.9.1 and numpy (`pip_freeze_binding.txt`, taken after they
   were installed): 10 of 10 tests pass (`session.log`).
2. ComfyUI a7169322 with ComfyUI-DFloat11-Extended 414506d, `--cache-none`
   (`comfyui_load_test_lumina2.json`, `comfyui_server.log`, the PNGs): five prompts; each
   sampler executed by ComfyUI's own messages (no `execution_cached` node) and by the
   server log (13.30-14.81 s). BF16, df11pack's DF11 file, BF16 again and DF11 again give
   the same pixels; another seed differs. The driver exits 0 (`pass`).
3. The cache detection, checked to be able to fail: a separate server with its cache on,
   the same BF16 prompt twice (`cache_detection_check.json`,
   `comfyui_server_cache_on.log`): the first run executed the sampler (12.94 s); the
   second was served from cache (every node, the sampler included, listed as cached;
   0.00 s), and the driver reports it as not executed.
