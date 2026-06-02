#!/bin/bash

SCRIPT_DIR=$(dirname "$(realpath "$0")")
LLMEVAL_DIR=$(dirname "$SCRIPT_DIR")
LLMEVAL_DIR=$(dirname "$LLMEVAL_DIR")
LLMEVAL_DIR=$(dirname "$LLMEVAL_DIR")

cd "$LLMEVAL_DIR"/cli || exit 1
echo "Running in llmeval directory: $(pwd)"

python3 disturb_cli.py \
    --data_path /opt/tiger/cmg_eval/datasets/commits.csv \
    --commit_message_key developer_message \
    --commit_diff_key git_diff_u3 \
    --save_dir /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/400_triplets \
    --openai_model gpt-4-0613