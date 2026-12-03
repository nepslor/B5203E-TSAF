#!/usr/bin/env bash
# Download the raw benchmark data that the scripts read into a new folder (default: data_new/).
#
#   ./download_data.sh [folder] [--latest]
#
# GIFT-Eval and fev-bench are pinned to the commits used for the lesson; --latest takes their current main branch.
# EnergyBench is a live benchmark, so its snapshot is always today's and its numbers will differ from the lesson's.
# Point the scripts at the new folder with:  FM_DATA_DIR=<folder> uv run python scripts/<script>.py
set -euo pipefail
cd "$(dirname "$0")"

GIFT_SHA=40124b11a577684c4dc9293cc00dbd5265d9d0a1   # SalesforceAIResearch/gift-eval, 2 Dec 2026
FEV_SHA=926e5a1652a505997888f5fa12d56c594899f9d1    # autogluon/fev, 2 Dec 2026
OUT=data_new
for arg in "$@"; do
  case "$arg" in
    --latest) GIFT_SHA=main; FEV_SHA=main ;;
    *) OUT="$arg" ;;
  esac
done
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

fetch() {  # fetch <repository> <commit or branch> <folder inside the repository> <name>
  git init -q "$TMP/$4"
  git -C "$TMP/$4" remote add origin "$1"
  git -C "$TMP/$4" sparse-checkout set --no-cone "/$3/"
  git -C "$TMP/$4" fetch -q --depth 1 --filter=blob:none origin "$2"
  git -C "$TMP/$4" checkout -q FETCH_HEAD
}

echo "GIFT-Eval results ($GIFT_SHA)"
fetch https://github.com/SalesforceAIResearch/gift-eval.git "$GIFT_SHA" results gifteval
mkdir -p "$OUT/gifteval"
rsync -a --delete --include='*/' --include='all_results.csv' --include='config.json' --exclude='*' \
  "$TMP/gifteval/results/" "$OUT/gifteval/results/"

echo "fev-bench results ($FEV_SHA)"
fetch https://github.com/autogluon/fev.git "$FEV_SHA" benchmarks/fev_bench/results fev
mkdir -p "$OUT/fev"
rsync -a --delete --include='*.csv' --exclude='*' "$TMP/fev/benchmarks/fev_bench/results/" "$OUT/fev/results/"

echo "EnergyBench snapshot ($(date +%F))"
mkdir -p "$OUT/energybench"
curl -sSfL https://energybench.foretec.co/data/summary.json -o "$OUT/energybench/data_summary.json"

# Dataset sizes from the GIFT-Eval paper (Table 13) do not change with the results
if [ ! "$OUT/gifteval_paper_table13.csv" -ef data/gifteval_paper_table13.csv ]; then
  cp data/gifteval_paper_table13.csv "$OUT/"
fi
echo "Done: $OUT ($(ls "$OUT/gifteval/results" | wc -l | tr -d ' ') GIFT-Eval entries, $(ls "$OUT/fev/results" | wc -l | tr -d ' ') fev-bench result files)"
