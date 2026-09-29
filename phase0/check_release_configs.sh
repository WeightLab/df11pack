#!/usr/bin/env bash
# config.json of published single-file DF11 releases against df11pack's for the same
# definition and the real source's config.json. df11pack's config.json depends on the
# definition and the source config only, so each check compresses the definition's
# synthetic stand-in (phase0/corpus/synthetic/<definition>, gitignored: made by
# phase0/make_synthetic.py) with the real source's config.json beside it (the revision
# in phase0/fixtures/real_headers/<definition>.json). "CRLF": equal once each line's
# trailing carriage return is removed.
#   phase0/check_release_configs.sh > phase0/results/multimodal/config_json_check.txt
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); BIN=${BIN:-$ROOT/target/release/df11pack}
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
echo "# $(date -u +%F) df11pack $(git -C "$ROOT" rev-parse --short HEAD); phase0/check_release_configs.sh"
# definition:release repo
for pair in qwen3-vl-mingyi:mingyi456/Qwen3-VL-8B-Instruct-DF11 qwen3-vl-mingyi:mingyi456/Qwen3-VL-8B-Thinking-DF11 \
            qwen2.5-vl-mingyi:mingyi456/Qwen2.5-VL-7B-Instruct-DF11 qwen2.5-omni-mingyi:mingyi456/Qwen2.5-Omni-7B-DF11 \
            qwen3.5-mingyi:mingyi456/Qwen3.5-9B-DF11 chroma-base-diffusers-mingyi:mingyi456/Chroma1-Base-DF11 \
            qwen-image-diffusers-single:DFloat11/Qwen-Image-DF11; do
    d=${pair%%:*}; r=${pair##*:}; n=$(basename "$r")
    stand=$ROOT/phase0/corpus/synthetic/$d
    [ -f "$stand/model.safetensors" ] || { echo "$r: FAILED, no stand-in $stand (run phase0/make_synthetic.py $d)"; continue; }
    # the real source config at the pinned revision (the Thinking release reads its own source)
    src=$(python3 -c "
import json, os
h = json.load(open('$ROOT/phase0/fixtures/real_headers/$d.json'))['source']
f = next(iter(h['files'])); sub = os.path.dirname(f)
repo, sha = h['repo'], h['sha']
if '$n' == 'Qwen3-VL-8B-Thinking-DF11':
    import urllib.request
    repo = 'Qwen/Qwen3-VL-8B-Thinking'
    sha = json.load(urllib.request.urlopen('https://huggingface.co/api/models/' + repo))['sha']
print(repo, sha, (sub + '/' if sub else '') + 'config.json')")
    read -r srepo ssha scfg <<< "$src"
    rev=$(python3 -c "import json,urllib.request; print(json.load(urllib.request.urlopen('https://huggingface.co/api/models/$r'))['sha'])")
    mkdir -p "$T/src_$n"
    ln -sf "$stand/model.safetensors" "$T/src_$n/model.safetensors"
    curl -sfL "https://huggingface.co/$srepo/resolve/$ssha/$scfg" -o "$T/src_$n/config.json" \
        || { echo "$r: FAILED download of the source config ($srepo@$ssha $scfg)"; continue; }
    curl -sfL "https://huggingface.co/$r/resolve/$rev/config.json" -o "$T/$n.json" \
        || { echo "$r: FAILED download of the release config"; continue; }
    if ! "$BIN" compress "$T/src_$n" --arch "$d" -o "$T/out_$n" > "$T/log_$n" 2>&1; then
        echo "$r: FAILED compress: $(tail -1 "$T/log_$n")"; continue
    fi
    if cmp -s "$T/$n.json" "$T/out_$n/config.json"; then s="identical"
    elif cmp -s <(sed 's/\r$//' "$T/$n.json") "$T/out_$n/config.json"; then s="identical except CRLF line endings in the release"
    else s="DIFFERS: release keys $(python3 -c "import json; print(list(json.load(open('$T/$n.json'))))"), ours $(python3 -c "import json; print(list(json.load(open('$T/out_$n/config.json'))))")"; fi
    mt=$(python3 -c "import json; print(json.load(open('$T/src_$n/config.json')).get('model_type'))")
    echo "$r@${rev:0:10} (source $srepo@${ssha:0:10}, model_type $mt): $s"
done
