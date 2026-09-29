# Follow-up session, 2026-09-29

RunPod Secure Cloud NVIDIA A40 48 GB, driver 580.159.04, Intel Xeon Gold 6342, image
runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404. Rented 13:01:06 UTC at $0.49/h,
deleted 13:08:35 after every file was fetched (7.5 minutes; balance 7.85 before, 7.82
after: $0.03 by balance; 7.5 min x $0.49/h = $0.06, estimated; billing may lag; image,
price and balances transcribed from the RunPod command output, no data file). Script: `gpu_session/run_mingyi_followup.sh` at df11pack 2b5cfca, the commit
that added the predictions (`../PREDICTIONS_followup.md`). Log: `session.log`,
`console.log`; GPU: `gpu_monitor.csv`.

1. The binding, built on the pod with torch 2.9.1 (`pip_freeze_binding.txt`): 8 of 9
   tests passed; the state_dict test failed with "No module named 'numpy'":
   safetensors' `save_file` for torch tensors goes through numpy, and the pod's
   environment had none. numpy is now in the package's `torch` extra and in the docs.
   With numpy installed by hand on the pod (2.5.3, transcribed from the terminal: the
   pip freeze was taken before), all 9 passed (`binding_tests_with_numpy.txt`, the test
   output copied from the terminal: no header, weaker evidence), the state_dict and
   shared-tensor tests included. That was df11pack 2b5cfca; the binding's checks changed
   after (a review), so its torch tests were run again on the final version (below).
   The committed script now installs numpy itself.
2. ComfyUI a7169322 with ComfyUI-DFloat11-Extended 414506d, server started with
   `--cache-none` (`comfyui_server.log`, `comfyui_load_test_lumina2.json`, the PNGs):
   five prompts, each executed (server: 15.08, 14.59, 13.21, 14.74, 13.69 s). BF16,
   df11pack's DF11 file (SHA-256 cf33f6d2..., mingyi456's release), BF16 again and DF11
   again give the same pixels (768 x 768, 0 differ, same SHA-256); BF16 with another seed
   differs in 589,629 of 589,824 pixels.
