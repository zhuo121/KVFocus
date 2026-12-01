#!/bin/bash
# KVFocus dataset setup: download the evaluation datasets into $CACHEFLEX_DATASETS
# and apply the local-path patch the LongBench loader needs.
#
# After this script you should have:
#   $CACHEFLEX_DATASETS/LongBench/                        (data.zip + patched LongBench.py)
#   $CACHEFLEX_DATASETS/MultiHopRAG/{MultiHopRAG.json, corpus.json}
#   llm_benchmarks/data_sets/PaulGrahamEssays/*.txt       (49 essays, MANIFEST.sha256-verified)
#
# Usage (downloads can take a while; run inside screen/tmux on a flaky link):
#   bash setup_datasets.sh
#
# Idempotent: safe to re-run. huggingface-cli skips already-downloaded files;
# the LongBench patch is re-applied every run (harmless).
set -euo pipefail

source "$(dirname "$0")/paths.sh"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
# NOTE: do not set HF_HUB_DISABLE_XET=1. Large files (e.g. LongBench/data.zip) go
# through the native xet client (needs the hf_xet package) with fast parallel chunked
# downloads; disabling xet falls back to a slow single-connection HTTP.

mkdir -p "$CACHEFLEX_DATASETS"

# =====================================================================
# LongBench
#   covers: hotpotqa, musique, 2wikimqa, multi_news, samsum
#   (all loaded through the LongBench.py loader shipped inside data.zip)
# =====================================================================
echo "=== [LongBench] download ==="
LB_DIR="$CACHEFLEX_DATASETS/LongBench"
huggingface-cli download THUDM/LongBench --repo-type dataset --local-dir "$LB_DIR"

# Key patch: point LongBench.py's _URL at the local data.zip.
# The stock _URL is hardcoded to https://huggingface.co/... (unreachable on some
# networks). dl_manager.download_and_extract() accepts a local path and extracts
# offline. The patch must be re-applied after every (re)download, hence it lives
# right after the download step.
echo "=== [LongBench] patch LongBench.py _URL -> local data.zip ==="
sed -i "s|^_URL = .*|_URL = r\"$LB_DIR/data.zip\"|" "$LB_DIR/LongBench.py"
grep -n "^_URL" "$LB_DIR/LongBench.py"

# Clear the datasets script/arrow caches so the re-patched LongBench.py takes effect
rm -rf ~/.cache/huggingface/modules/datasets_modules/datasets/LongBench 2>/dev/null || true
rm -rf ~/.cache/huggingface/datasets/long_bench 2>/dev/null || true

# =====================================================================
# MultiHopRAG
#   official source: HF dataset yixuantt/MultiHopRAG
#   (from github.com/yixuantt/MultiHop-RAG)
# =====================================================================
echo "=== [MultiHopRAG] download ==="
MHR_DIR="$CACHEFLEX_DATASETS/MultiHopRAG"
mkdir -p "$MHR_DIR"
huggingface-cli download yixuantt/MultiHopRAG --repo-type dataset --local-dir "$MHR_DIR"

# =====================================================================
# PaulGrahamEssays (needle-task haystack)
#   upstream: github.com/gkamradt/needle-in-a-haystack,
#   path needlehaystack/PaulGrahamEssays (pinned commit, sha256-verified
#   against MANIFEST.sha256)
# =====================================================================
echo "=== [PaulGrahamEssays] download ==="
python "$(dirname "$0")/llm_benchmarks/data_sets/PaulGrahamEssays/download.py"

echo "=== dataset setup done ==="
