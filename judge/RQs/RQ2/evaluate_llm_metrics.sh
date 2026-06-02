#!/bin/bash

SCRIPT_DIR=$(dirname "$(realpath "$0")")
LLMEVAL_DIR=$(dirname "$SCRIPT_DIR")
LLMEVAL_DIR=$(dirname "$LLMEVAL_DIR")

cd "$LLMEVAL_DIR"/cli || exit 1
echo "Running in llmeval directory: $(pwd)"

python3 llm_evaluate_cli.py \
    --dimension unified \
    --prompt_strategy few-shot-cot \
    --data_path /opt/tiger/cmg_eval/datasets/commits.csv \
    --commit_message_key generated_message \
    --commit_diff_key git_diff_u3 \
    --save_dir /opt/tiger/cmg_eval/RQs/RQ2/llm_evaluated/v1 \
    --openai_model gpt-4-0613 \
    --openai_temperature 0.25

python3 llm_evaluate_cli.py \
    --dimension unified \
    --prompt_strategy few-shot-cot \
    --data_path /opt/tiger/cmg_eval/datasets/commits.csv \
    --commit_message_key generated_message \
    --commit_diff_key git_diff_u3 \
    --save_dir /opt/tiger/cmg_eval/RQs/RQ2/llm_evaluated/v2 \
    --openai_model gpt-4-0613 \
    --openai_temperature 0.25

python3 llm_evaluate_cli.py \
    --dimension unified \
    --prompt_strategy few-shot-cot \
    --data_path /opt/tiger/cmg_eval/datasets/commits.csv \
    --commit_message_key generated_message \
    --commit_diff_key git_diff_u3 \
    --save_dir /opt/tiger/cmg_eval/RQs/RQ2/llm_evaluated/v3 \
    --openai_model gpt-4-0613 \
    --openai_temperature 0.25