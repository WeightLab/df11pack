#!/usr/bin/env bash
# config.json of mingyi456's single-file transformers releases against df11pack's for the
# same definition. df11pack's is made by compressing the definition's synthetic stand-in
# (phase0/corpus/synthetic/<definition>; config.json depends on the definition only).
# "CRLF": equal once carriage returns are removed.
#   phase0/check_release_configs.sh > phase0/results/multimodal/config_json_check.txt
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); BIN=${BIN:-$ROOT/target/release/df11pack}
T=$(mktemp -d); trap 'rm -rf $T' EXIT
echo "# $(date -u +%F) df11pack $(git -C $ROOT rev-parse --short HEAD); phase0/check_release_configs.sh"
for pair in qwen3-vl-mingyi:Qwen3-VL-8B-Instruct-DF11 qwen3-vl-mingyi:Qwen3-VL-8B-Thinking-DF11 \
            qwen2.5-vl-mingyi:Qwen2.5-VL-7B-Instruct-DF11 qwen2.5-omni-mingyi:Qwen2.5-Omni-7B-DF11 \
            qwen3.5-mingyi:Qwen3.5-9B-DF11; do
    d=${pair%%:*}; r=${pair##*:}
    rev=$(python3 -c "import json,urllib.request; print(json.load(urllib.request.urlopen('https://huggingface.co/api/models/mingyi456/$r'))['sha'])")
    curl -sfL https://huggingface.co/mingyi456/$r/resolve/$rev/config.json -o $T/$r.json || { echo "$r: FAILED download"; continue; }
    $BIN compress $ROOT/phase0/corpus/synthetic/$d --arch $d -o $T/out_$r > /dev/null 2>&1 || { echo "$r: FAILED compress"; continue; }
    if cmp -s $T/$r.json $T/out_$r/config.json; then s="identical"
    elif cmp -s <(tr -d '\r' < $T/$r.json) $T/out_$r/config.json; then s="identical except CRLF line endings in the release"
    else s="DIFFERS"; fi
    echo "$r@${rev:0:10}: $s"
done
