#!/usr/bin/env bash
# One rented-GPU session (2026-09-29) for what the 2026-09-26 replies to mingyi456 promised,
# predictions in phase0/results/multimodal/PREDICTIONS.md (committed before the run):
#   A  synthetic fixtures (official compress_model on stand-in models) for the four new
#      multimodal definitions (frozen and tested after fetching, with the others).
#   B  byte comparison against his releases: Qwen3-VL-8B Instruct and Thinking,
#      Qwen2.5-VL-7B, Qwen2.5-Omni-7B, Qwen3.5-9B (source cast to BF16), and Krea-2
#      (source cast to BF16; the 2026-09-26 reply said so without checking).
#   C  ComfyUI with ComfyUI-DFloat11-Extended on the GPU: Lumina-Image-2.0 from
#      df11pack's DF11 file against the BF16 model, same seed, pixel for pixel.
# Run from the repository root on the pod: bash gpu_session/run_mingyi_checks.sh
set -uo pipefail
ROOT=$PWD; W=${W:-/root/w}; X=${X:-/root/x}; mkdir -p $W $X
R=$ROOT/phase0/results/multimodal; mkdir -p $R
LOG=$R/session.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
[ -s COMMIT ] || { echo "FAILED: no COMMIT file (the commit this copy was made from)"; exit 1; }
log "start; df11pack $(cat COMMIT); $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader); $(lscpu | sed -n 's/^Model name: *//p' | head -1); $(nproc) CPUs"
nvidia-smi --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw,utilization.gpu,memory.used \
    --format=csv -l 5 > $R/gpu_monitor.csv 2>&1 &
MON=$!

# Python for phase0 (official compressor, casting, downloads); torch from the image.
[ -x $X/venv/bin/python ] || python3 -m venv --system-site-packages $X/venv
PY=$X/venv/bin/python
$X/venv/bin/pip install -q -r phase0/requirements.txt || { log "FAILED: pip install"; exit 1; }
$X/venv/bin/pip freeze > $R/pip_freeze_phase0.txt
# df11pack from this commit (the definitions are built into the binary).
command -v cargo > /dev/null || { curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > /dev/null 2>&1; }
export PATH=$HOME/.cargo/bin:$PATH
cargo build --release -q || { log "FAILED: cargo build"; exit 1; }
BIN=$ROOT/target/release/df11pack
log "df11pack: $($BIN --version); rustc $(rustc --version)"

# A: synthetic fixtures
for d in qwen3-vl-mingyi qwen2.5-vl-mingyi qwen2.5-omni-mingyi qwen3.5-mingyi; do
    log "A: synthetic fixture $d"
    $PY phase0/make_synthetic.py $d 2>&1 | tail -3 | tee -a "$LOG"
done
# (fetched back; freeze_fixtures.py and the Rust tests run where the other fixtures are)

# B: byte comparison against the releases (revisions: the ones the real headers were read at)
rev() {   # definition source|release -> the revision its real header was read at; never empty
    local r; r=$($PY -c "import json; print(json.load(open('phase0/fixtures/real_headers/$1.json'))['$2']['sha'])") \
        && [ -n "$r" ] || { log "FAILED: no revision for $1 $2"; exit 1; }
    echo "$r"
}
check() {   # name definition source_repo release_repo release_file [CAST=1]
    local name=$1 def=$2 src=$3 rel=$4 relf=$5; shift 5
    log "B: $name"
    env "$@" PY=$PY BIN=$BIN RAM=16G RESULTS=multimodal bash phase0/check_comfyui_release.sh $name \
        $src "$(rev "$def" source)" '*' $rel "$(rev "$def" release)" $relf $def $W/$name > $W/check.out 2>&1
    log "  exit $?"; grep -E "CHECK|FAILED|config|tensors compared" $W/check.out | tee -a "$LOG"
    rm -rf "${W:?}/$name"
}
check qwen3-vl-8b-instruct qwen3-vl-mingyi Qwen/Qwen3-VL-8B-Instruct mingyi456/Qwen3-VL-8B-Instruct-DF11 model.safetensors
log "B: qwen3-vl-8b-thinking (same definition; revisions read now)"
TS=$($PY -c "from huggingface_hub import HfApi; print(HfApi().model_info('Qwen/Qwen3-VL-8B-Thinking').sha)")
TR=$($PY -c "from huggingface_hub import HfApi; print(HfApi().model_info('mingyi456/Qwen3-VL-8B-Thinking-DF11').sha)")
PY=$PY BIN=$BIN RAM=16G RESULTS=multimodal bash phase0/check_comfyui_release.sh qwen3-vl-8b-thinking \
    Qwen/Qwen3-VL-8B-Thinking $TS '*' mingyi456/Qwen3-VL-8B-Thinking-DF11 $TR model.safetensors qwen3-vl-mingyi $W/thinking \
    2>&1 | grep -E "CHECK|FAILED|config|tensors compared" | tee -a "$LOG"; rm -rf "${W:?}/thinking"
check qwen2.5-vl-7b qwen2.5-vl-mingyi Qwen/Qwen2.5-VL-7B-Instruct mingyi456/Qwen2.5-VL-7B-Instruct-DF11 model.safetensors
check qwen2.5-omni-7b qwen2.5-omni-mingyi Qwen/Qwen2.5-Omni-7B mingyi456/Qwen2.5-Omni-7B-DF11 model.safetensors
check qwen3.5-9b qwen3.5-mingyi Qwen/Qwen3.5-9B mingyi456/Qwen3.5-9B-DF11 model.safetensors CAST=1
log "B: krea2 (single file, cast to BF16)"
env CAST=1 PY=$PY BIN=$BIN RAM=16G bash phase0/check_comfyui_release.sh krea2 \
    Comfy-Org/Krea-2 "$(rev krea2-comfyui source)" diffusion_models/krea2_raw_bf16.safetensors \
    mingyi456/Krea-2-Raw-DF11-ComfyUI "$(rev krea2-comfyui release)" krea2_raw_bf16-DF11.safetensors krea2-comfyui $W/krea2 \
    2>&1 | grep -E "CHECK|FAILED|tensors compared|cast" | tee -a "$LOG"; rm -rf "${W:?}/krea2"

# C: ComfyUI load test on the GPU
C=$X/ComfyUI
[ -d $C ] || git clone -q https://github.com/comfyanonymous/ComfyUI $C
[ -d $C/custom_nodes/ComfyUI-DFloat11-Extended ] || git clone -q https://github.com/mingyi456/ComfyUI-DFloat11-Extended $C/custom_nodes/ComfyUI-DFloat11-Extended
[ -x $X/cvenv/bin/python ] || python3 -m venv --system-site-packages $X/cvenv
CPY=$X/cvenv/bin/python
# dfloat11 0.5.0 imports no_init_weights from transformers 4.x (moved in 5.x): pin 4.x.
$X/cvenv/bin/pip install -q -r $C/requirements.txt 'transformers==4.57.6' 'dfloat11[cuda12]==0.5.0' huggingface_hub \
    || { log "FAILED: pip install (ComfyUI)"; exit 1; }
$X/cvenv/bin/pip freeze > $R/pip_freeze_comfyui.txt
log "C: ComfyUI $(git -C $C rev-parse --short HEAD), Extended $(git -C $C/custom_nodes/ComfyUI-DFloat11-Extended rev-parse --short HEAD)"
LREV=$(rev lumina2-comfyui source)
for f in split_files/diffusion_models/lumina_2_model_bf16.safetensors:diffusion_models \
         split_files/text_encoders/gemma_2_2b_fp16.safetensors:text_encoders split_files/vae/ae.safetensors:vae; do
    $PY -c "
from huggingface_hub import hf_hub_download; import shutil
p = hf_hub_download('Comfy-Org/Lumina_Image_2.0_Repackaged', '${f%%:*}', revision='$LREV', local_dir='$W/lumina')
shutil.copy(p, '$C/models/${f##*:}/')" 2>&1 | tail -1
done
$BIN compress $C/models/diffusion_models/lumina_2_model_bf16.safetensors --arch lumina2-comfyui -o $W/lumina_df11 2>&1 | tail -1 | tee -a "$LOG"
cp $W/lumina_df11/model.safetensors $C/models/diffusion_models/lumina2_df11pack.safetensors
sha256sum $C/models/diffusion_models/lumina2_df11pack.safetensors | cut -c1-64 | sed 's/^/C: df11pack Lumina file sha256 /' | tee -a "$LOG"
(cd $C && $CPY main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch > $R/comfyui_server.log 2>&1 &)
for _ in $(seq 1 60); do curl -s 127.0.0.1:8188/system_stats > /dev/null && break; sleep 5; done
curl -s 127.0.0.1:8188/system_stats > /dev/null || { log "FAILED: the ComfyUI server did not start"; exit 1; }
log "C: Lumina-Image-2.0 (comfyui_load_test.py; at 8230e5c: BF16 twice and DF11 once)"
$CPY gpu_session/comfyui_load_test.py --bf16 lumina_2_model_bf16.safetensors --df11 lumina2_df11pack.safetensors \
    --clip gemma_2_2b_fp16.safetensors --vae ae.safetensors --out $R/comfyui_load_test_lumina2.json 2>&1 | tee -a "$LOG"
cp $C/output/*.png $R/ || log "FAILED: no image written"
pkill -f "main.py --listen 127.0.0.1 --port 8188" || true
kill $MON
sed -i "s#$W/#<workdir>/#g; s#$X/#<x>/#g; s#$ROOT/#<df11pack>/#g" $R/session.log $R/comfyui_server.log
log "ALL DONE"
