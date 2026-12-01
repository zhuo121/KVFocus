#!/bin/bash
# KVFocus path configuration — pure environment variables, no machine-specific logic.
# Source this file before running the eval scripts (setup_datasets.sh sources it
# automatically). Edit the defaults below to match your environment.
# shellcheck shell=bash

# Repository root (the directory this file lives in).
export CACHEFLEX_CODE_ROOT="${CACHEFLEX_CODE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

# Dataset root (populated by setup_datasets.sh).
export CACHEFLEX_DATASETS="${CACHEFLEX_DATASETS:-$HOME/kvfocus_datasets}"

# Model root: HF repo id or local directory; pass it to the eval script via --model.
export CACHEFLEX_MODELS="${CACHEFLEX_MODELS:-$HOME/kvfocus_models}"

# Scratch / output roots.
export CACHEFLEX_DUMPS_ROOT="${CACHEFLEX_DUMPS_ROOT:-$HOME/kvfocus_dumps}"
export CACHEFLEX_LOGS_ROOT="${CACHEFLEX_LOGS_ROOT:-$HOME/kvfocus_logs}"
export CACHEFLEX_SCRIPTS_DIR="${CACHEFLEX_SCRIPTS_DIR:-$CACHEFLEX_CODE_ROOT/scripts}"
