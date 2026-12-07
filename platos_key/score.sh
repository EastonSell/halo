#!/usr/bin/env bash
# Scores a model on the fact eval; the last line is JSON whose `score` is the headline accuracy.
#   bash platos_key/score.sh MODEL [SEED]          # the published eval; the seed picks the examples in the prompts
#   bash platos_key/score.sh MODEL SEED fresh      # new items the seed draws from the reserve entities
# PK_DATA: a local copy of the published data, in place of the Hub's.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
model=${1:?usage: score.sh MODEL [SEED] [fresh]}
seed=${2:-0}
if [ -e "$model" ]; then model=$(cd "$model" && pwd); fi
# shellcheck source=submission.env
source "$repo/platos_key/submission.env"
data=${PK_DATA:-$(bash "$repo/platos_key/download.sh" "$DATASET" --repo-type dataset --revision "$DATASET_REVISION" --quiet | tail -1)}
data=$(cd "$data" && pwd)
items=$data/eval/eval.jsonl
export PYTHONPATH="$repo:$repo/platos_key"
cd "$repo/platos_key"
if [ "${3:-}" = fresh ]; then
  items=$(mktemp -d)/fresh-$seed.jsonl
  python -m pk.evalset --catalogue "$data/catalogue/facts.jsonl" --train "$data/training/train.jsonl" --pool reserve \
    --seed "$seed" --out "$items"
fi
python -m pk.evaluate --model "$model" --data "$items" --seed "$seed"
