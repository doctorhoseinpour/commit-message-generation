#!/bin/bash

SCRIPT_DIR=$(dirname "$(realpath "$0")")
LLMEVAL_DIR=$(dirname "$SCRIPT_DIR")
LLMEVAL_DIR=$(dirname "$LLMEVAL_DIR")

cd "$LLMEVAL_DIR"/cli || exit 1
echo "Running in llmeval directory: $(pwd)"

python3 auto_evaluate_cli.py \
    --data_path /opt/tiger/cmg_eval/datasets/commits.csv \
    --ref developer_message \
    --gen generated_message \
    --save_path /opt/tiger/cmg_eval/RQs/RQ2/auto_evaluated/evaluated_commit_messages.csv \
    --export_details

echo "finished"