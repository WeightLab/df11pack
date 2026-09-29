#!/usr/bin/env bash
# Follow-up to run_mingyi_checks.sh (2026-09-29), predictions in
# phase0/results/multimodal/PREDICTIONS_followup.md (committed before the run):
#   A  the Python binding built on the pod (torch present): all its tests, the state_dict
#      ones included, which were skipped where it was built.
#   B  ComfyUI, Lumina-Image-2.0 again with the server's cache off (--cache-none): BF16 and
#      df11pack's DF11 file, each twice, and BF16 with another seed.
# Run from the repository root on the pod: bash gpu_session/run_mingyi_followup.sh
set -uo pipefail
ROOT=$PWD; W=${W:-/root/w}; X=${X:-/root/x}; mkdir -p $W $X
R=$ROOT/phase0/results/multimodal/${RUN:-followup}; mkdir -p $R   # RUN=final: the rerun on the final code
LOG=$R/session.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
[ -s COMMIT ] || { echo "FAILED: no COMMIT file (the commit this copy was made from)"; exit 1; }
log "start; df11pack $(cat COMMIT); $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader); $(lscpu | sed -n 's/^Model name: *//p' | head -1)"
nvidia-smi --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw,utilization.gpu,memory.used \
    --format=csv -l 5 > $R/gpu_monitor.csv 2>&1 &
MON=$!
command -v cargo > /dev/null || { curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > /dev/null 2>&1; }
export PATH=$HOME/.cargo/bin:$PATH
cargo build --release -q || { log "FAILED: cargo build"; exit 1; }
BIN=$ROOT/target/release/df11pack
log "df11pack: $($BIN --version); rustc $(rustc --version)"

# A: the binding, with torch from the image
[ -x $X/venv/bin/python ] || python3 -m venv --system-site-packages $X/venv
PY=$X/venv/bin/python
$X/venv/bin/pip install -q maturin safetensors numpy huggingface_hub \
    || { log "FAILED: pip install"; exit 1; }   # numpy: safetensors writes torch tensors through it
(cd python && VIRTUAL_ENV=$X/venv PATH=$X/venv/bin:$PATH maturin develop --release -q) || { log "FAILED: maturin"; exit 1; }
$X/venv/bin/pip freeze > $R/pip_freeze_binding.txt
log "A: binding tests (torch $($PY -c 'import torch; print(torch.__version__)'))"
$PY -m unittest discover -s python/tests -v >> "$LOG" 2>&1; log "A: binding tests exit $?"

# B: ComfyUI with --cache-none
C=$X/ComfyUI
[ -d $C ] || git clone -q https://github.com/comfyanonymous/ComfyUI $C
[ -d $C/custom_nodes/ComfyUI-DFloat11-Extended ] || git clone -q https://github.com/mingyi456/ComfyUI-DFloat11-Extended $C/custom_nodes/ComfyUI-DFloat11-Extended
git -C $C checkout -q a7169322; git -C $C/custom_nodes/ComfyUI-DFloat11-Extended checkout -q 414506d
[ -x $X/cvenv/bin/python ] || python3 -m venv --system-site-packages $X/cvenv
CPY=$X/cvenv/bin/python
$X/cvenv/bin/pip install -q -r $C/requirements.txt 'transformers==4.57.6' 'dfloat11[cuda12]==0.5.0' huggingface_hub \
    || { log "FAILED: pip install (ComfyUI)"; exit 1; }
$X/cvenv/bin/pip freeze > $R/pip_freeze_comfyui.txt
log "B: ComfyUI $(git -C $C rev-parse --short HEAD), Extended $(git -C $C/custom_nodes/ComfyUI-DFloat11-Extended rev-parse --short HEAD)"
LREV=$($PY -c "import json; print(json.load(open('phase0/fixtures/real_headers/lumina2-comfyui.json'))['source']['sha'])")
for f in split_files/diffusion_models/lumina_2_model_bf16.safetensors:diffusion_models \
         split_files/text_encoders/gemma_2_2b_fp16.safetensors:text_encoders split_files/vae/ae.safetensors:vae; do
    $PY -c "
from huggingface_hub import hf_hub_download; import shutil
p = hf_hub_download('Comfy-Org/Lumina_Image_2.0_Repackaged', '${f%%:*}', revision='$LREV', local_dir='$W/lumina')
shutil.copy(p, '$C/models/${f##*:}/')" 2>&1 | tail -1
done
$BIN compress $C/models/diffusion_models/lumina_2_model_bf16.safetensors --arch lumina2-comfyui -o $W/lumina_df11 2>&1 | tail -1 | tee -a "$LOG"
cp $W/lumina_df11/model.safetensors $C/models/diffusion_models/lumina2_df11pack.safetensors
sha256sum $C/models/diffusion_models/lumina2_df11pack.safetensors | cut -c1-64 | sed 's/^/B: df11pack Lumina file sha256 /' | tee -a "$LOG"
(cd $C && $CPY main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch --cache-none > $R/comfyui_server.log 2>&1 &)
for _ in $(seq 1 60); do curl -s 127.0.0.1:8188/system_stats > /dev/null && break; sleep 5; done
curl -s 127.0.0.1:8188/system_stats > /dev/null || { log "FAILED: the ComfyUI server did not start"; exit 1; }
log "B: BF16, DF11, BF16, DF11, BF16 with another seed (--cache-none)"
$CPY gpu_session/comfyui_load_test.py --bf16 lumina_2_model_bf16.safetensors --df11 lumina2_df11pack.safetensors \
    --clip gemma_2_2b_fp16.safetensors --vae ae.safetensors --out $R/comfyui_load_test_lumina2.json >> "$LOG" 2>&1
log "B: load test exit $?"
grep "Prompt executed" $R/comfyui_server.log | tee -a "$LOG"
cp $C/output/*.png $R/ || log "FAILED: no image written"
P8188=$(pgrep -f "port 8188 --disable-auto-launch --cache-none" | head -1); [ -n "$P8188" ] && kill "$P8188"
kill $MON
sed -i "s#$W/#<workdir>/#g; s#$X/#<x>/#g; s#$ROOT/#<df11pack>/#g" $R/session.log $R/comfyui_server.log
log "ALL DONE"
