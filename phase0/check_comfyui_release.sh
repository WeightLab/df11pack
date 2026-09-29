#!/usr/bin/env bash
# Byte comparison of df11pack against a published single-file DF11 release (mingyi456's), CPU
# only: download the source and the release (pinned revisions), compress the source with
# df11pack, then compare every tensor byte for byte (verify_repack.py) and the files by SHA-256.
#   check_comfyui_release.sh NAME SRC_REPO SRC_REV SRC_FILE REL_REPO REL_REV REL_FILE ARCH [WORKDIR]
# SRC_FILE "*": every .safetensors and config.json of SRC_REPO (a transformers checkpoint).
# CAST=1: cast the source to BF16 first (phase0/cast_bf16.py), as the release was made.
# RESULTS=sub: results in phase0/results/sub/ (default comfyui). A release config.json, if
# any, is compared with df11pack's too.
# Output: phase0/results/<sub>/NAME.txt (and the df11pack log next to it).
set -uo pipefail
NAME=$1 SRC_REPO=$2 SRC_REV=$3 SRC_FILE=$4 REL_REPO=$5 REL_REV=$6 REL_FILE=$7 ARCH=$8 WD=${9:-/tmp/comfyui_check}
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
OUT=$HERE/results/${RESULTS:-comfyui}; mkdir -p $OUT $WD
PY=${PY:-python3}; BIN=${BIN:-$ROOT/target/release/df11pack}
R=$OUT/$NAME.txt
BINDIR=$(cd "$(dirname "$BIN")" 2>/dev/null && pwd || dirname "$BIN")
strip() {   # no local paths in the repo: work dir, repository, the binary's directory
    sed -i "s#$WD/#<workdir>/#g; s#$ROOT/#<df11pack>/#g; s#$BINDIR/#<bin>/#g; s#${HOME:-/nonexistent}/#<home>/#g" "$@"
}
finish() { strip $R $OUT/$NAME.df11pack.log 2>/dev/null; cat $R; exit $1; }
{
echo "# $(date -u +%FT%TZ) df11pack $($BIN --version 2>/dev/null) ($(git -C $ROOT rev-parse --short HEAD 2>/dev/null)), arch $ARCH"
echo "# source  $SRC_REPO@$SRC_REV $SRC_FILE"
echo "# release $REL_REPO@$REL_REV $REL_FILE"
echo "# machine: $(lscpu | sed -n 's/^Model name: *//p' | head -1), $(free -g | awk '/^Mem/{print $2}') GiB RAM, $(uname -sr)"
echo "# command: $(basename "$BIN") compress <source> --arch $ARCH --ram ${RAM:-2G}"
} > $R
: > $OUT/$NAME.df11pack.log
dl() { $PY -c "
from huggingface_hub import hf_hub_download
print(hf_hub_download('$1', '$3', revision='$2', local_dir='$WD/$4'))" 2>&1 | tail -1; }
if [ "$SRC_FILE" = "*" ]; then
    $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$SRC_REPO', revision='$SRC_REV', local_dir='$WD/src', allow_patterns=['*.safetensors', 'config.json'], max_workers=16)" > $WD/snapshot.log 2>&1 \
        || { echo "FAILED download: source snapshot: $(tail -1 $WD/snapshot.log)" >> $R; finish 1; }
    SRC=$WD/src
else
    SRC=$(dl $SRC_REPO $SRC_REV $SRC_FILE src)
fi
REL=$(dl $REL_REPO $REL_REV $REL_FILE rel)
[ -e "$SRC" ] && [ -f "$REL" ] || { echo "FAILED download: $SRC | $REL" >> $R; finish 1; }
if [ "${CAST:-0}" = 1 ]; then
    rm -rf $WD/src_bf16
    $PY $HERE/cast_bf16.py "$SRC" $WD/src_bf16 >> $R 2>&1 || { echo "FAILED: cast to BF16" >> $R; finish 1; }
    [ -d "$SRC" ] || SRC=$WD/src_bf16/$(basename "$SRC")
    [ -f "$SRC" ] || SRC=$WD/src_bf16
    echo "source cast to BF16 (phase0/cast_bf16.py)" >> $R
fi
# The release's config.json: absent is fine (ComfyUI files have none); present but not
# downloadable is a failure, not a skipped comparison.
HAS_CFG=$($PY -c "
from huggingface_hub import HfApi
print(int(HfApi().file_exists('$REL_REPO', 'config.json', revision='$REL_REV')))" 2>> $R) \
    || { echo "FAILED: could not ask whether the release has a config.json" >> $R; finish 1; }
RELCFG=""
if [ "$HAS_CFG" = 1 ]; then
    RELCFG=$(dl $REL_REPO $REL_REV config.json rel)
    [ -f "$RELCFG" ] || { echo "FAILED download: the release's config.json: $RELCFG" >> $R; finish 1; }
fi
rm -rf $WD/out
TIME=""; [ -x /usr/bin/time ] && TIME="/usr/bin/time -v"   # peak memory when GNU time exists
T0=$(date +%s)
$TIME $BIN compress "$SRC" --arch $ARCH -o $WD/out --ram ${RAM:-2G} > $OUT/$NAME.df11pack.log 2>&1
RC=$?
echo "df11pack exit $RC after $(( $(date +%s) - T0 )) s (log: $NAME.df11pack.log)" >> $R
[ $RC -eq 0 ] || { echo "FAILED: df11pack did not finish; no comparison" >> $R; finish 1; }
echo "## per tensor: release (left) against df11pack output (right)" >> $R
$PY $HERE/verify_repack.py "$REL" $WD/out >> $R 2>&1
VRC=$?
echo "## files (SHA-256)" >> $R
sha256sum "$REL" $WD/out/*.safetensors | sed "s#$WD/##" >> $R
H=$(sha256sum "$REL" $WD/out/*.safetensors | awk '{print $1}' | sort -u | wc -l)
N=$(ls $WD/out/*.safetensors 2>/dev/null | wc -l)
CFG_OK=1; CFG_NOTE=""
if [ -n "$RELCFG" ]; then
    if cmp -s "$RELCFG" $WD/out/config.json; then echo "config.json: identical" >> $R; CFG_NOTE=", config.json identical"
    elif cmp -s <(sed 's/\r$//' "$RELCFG") $WD/out/config.json; then
        echo "config.json: identical except line endings (the release's has CRLF)" >> $R
        CFG_NOTE=", config.json identical except its CRLF line endings"
    else echo "config.json: DIFFERS" >> $R; CFG_OK=0; fi
fi
if [ $VRC -eq 0 ] && [ $N -eq 1 ] && [ $H -eq 1 ] && [ $CFG_OK -eq 1 ]; then
    echo "CHECK: PASS (every tensor and the model file identical$CFG_NOTE)" >> $R; finish 0
fi
echo "CHECK: FAILED (verify exit $VRC, $N output files, $H distinct hashes, config ok $CFG_OK)" >> $R; finish 1
