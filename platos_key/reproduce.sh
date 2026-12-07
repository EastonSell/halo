#!/usr/bin/env bash
# Retrains the submitted model on one GPU of the Halo image from the published data, into OUTPUT_DIR/model.
#   bash platos_key/reproduce.sh OUTPUT_DIR [DATA_DIR]    # DATA_DIR: the data files; downloaded when left out
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?usage: reproduce.sh OUTPUT_DIR [DATA_DIR]}
mkdir -p "$out"
out=$(cd "$out" && pwd)
data=${2:-$out/hub/training}
# shellcheck source=submission.env
source "$repo/platos_key/submission.env"
if [ ! -f "$data/train.jsonl" ]; then
  bash "$repo/platos_key/download.sh" "$DATASET" --repo-type dataset --revision "$DATASET_REVISION" --include "training/*" --local-dir "$out/hub"
fi
cd "$data"
sha256sum -c "$repo/platos_key/submission.sha256"
export PYTHONPATH="$repo:$repo/platos_key" CUDA_DEVICE_MAX_CONNECTIONS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PK_EOS_CONFIG="$repo/platos_key/configs/submission-eos.yaml" PK_EOS_ARM=w10
for model in Qwen/Qwen3-1.7B-Base Qwen/Qwen3-8B-Base; do bash "$repo/platos_key/download.sh" "$model"; done
export HF_HUB_OFFLINE=1  # everything is downloaded by here
start=$SECONDS
python -m pk.eosrepair "$repo/platos_key/configs/submission-train.yaml" --output_dir="$out/checkpoint"
trained=$SECONDS
python -m pk.blend "$(ls -d "$out"/checkpoint/checkpoint-*)" "$out/model" --share 0.75
echo "training: $((trained - start)) s; blending with the base: $((SECONDS - trained)) s; the model is in $out/model"
