#!/bin/bash
# ==============================================================================
# Script to verify Knowledge Editing and Ripple Effects on Qwen2.5-1.5B-Instruct
# Edits President of the USA -> Donald Trump and checks First Lady
# ==============================================================================

set -e

MODE=${1:-"baseline"}

if [ "$MODE" = "baseline" ]; then
    echo "=========================================================="
    echo "Running Baseline: Editing President only (Testing Ripple Effect)"
    echo "=========================================================="
    python demo_edit_president.py \
        --mode baseline \
        --editing_method FT \
        --hparams_dir hparams/FT/qwen2.5-1.5b-it-mac.yaml \
        --prompt "The President of the USA is" \
        --target_new "Donald Trump" \
        --subject "President of the USA" \
        --rephrase "Who is currently the President of the United States?" \
        --locality_prompt "The President of France is" \
        --ripple_prompt "The First Lady of the United States is" \
        --ripple_target "Melania Trump"

elif [ "$MODE" = "chain" ]; then
    echo "=========================================================="
    echo "Running ChainEdit: Rule-Guided Chain Edit (President + First Lady)"
    echo "=========================================================="
    python demo_edit_president.py \
        --mode chain \
        --editing_method FT \
        --hparams_dir hparams/FT/qwen2.5-1.5b-it-mac.yaml \
        --prompt "The President of the USA is" \
        --target_new "Donald Trump" \
        --subject "President of the USA" \
        --rephrase "Who is currently the President of the United States?" \
        --locality_prompt "The President of France is" \
        --ripple_prompt "The First Lady of the United States is" \
        --ripple_target "Melania Trump"

elif [ "$MODE" = "eval" ]; then
    echo "=========================================================="
    echo "Running Benchmark Evaluation with edit_with_eval.py"
    echo "=========================================================="
    python edit_with_eval.py \
        --editing_method=FT \
        --hparams_dir=./hparams/FT/qwen2.5-1.5b-it-mac.yaml \
        --data_dir=data/my_edit.json \
        --datatype=knowedit
else
    echo "Usage: bash run_my_edit.sh [baseline|chain|eval]"
    exit 1
fi

