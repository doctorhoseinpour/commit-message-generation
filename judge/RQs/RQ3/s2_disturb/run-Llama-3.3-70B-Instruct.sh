#!/bin/bash

SCRIPT_DIR=$(dirname "$(realpath "$0")")
LLMEVAL_DIR=$(dirname "$SCRIPT_DIR")
LLMEVAL_DIR=$(dirname "$LLMEVAL_DIR")
LLMEVAL_DIR=$(dirname "$LLMEVAL_DIR")

cd "$LLMEVAL_DIR"/cli || exit 1
echo "Running in llmeval directory: $(pwd)"

python3 llm_evaluate_cli.py \
    --dimension unified \
    --prompt_strategy few-shot-cot \
    --data_path /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/342_triplets.csv \
    --commit_message_key developer_message \
    --commit_diff_key git_diff_u3 \
    --save_dir /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/llm_evaluated/Llama-3.3-70B-Instruct/developer_msg_v1 \
    --openai_model meta-llama/Llama-3.3-70B-Instruct \
    --openai_temperature 0

python3 llm_evaluate_cli.py \
    --dimension unified \
    --prompt_strategy few-shot-cot \
    --data_path /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/342_triplets.csv \
    --commit_message_key developer_message \
    --commit_diff_key git_diff_u3 \
    --save_dir /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/llm_evaluated/Llama-3.3-70B-Instruct/developer_msg_v2 \
    --openai_model meta-llama/Llama-3.3-70B-Instruct \
    --openai_temperature 0

python3 llm_evaluate_cli.py \
    --dimension unified \
    --prompt_strategy few-shot-cot \
    --data_path /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/342_triplets.csv \
    --commit_message_key developer_message \
    --commit_diff_key git_diff_u3 \
    --save_dir /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/llm_evaluated/Llama-3.3-70B-Instruct/developer_msg_v3 \
    --openai_model meta-llama/Llama-3.3-70B-Instruct \
    --openai_temperature 0

python3 llm_evaluate_cli.py \
    --dimension unified \
    --prompt_strategy few-shot-cot \
    --data_path /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/342_triplets.csv \
    --commit_message_key gpt-4-0613_v1 \
    --commit_diff_key git_diff_u3 \
    --save_dir /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/llm_evaluated/Llama-3.3-70B-Instruct/v1_msg_v1 \
    --openai_model meta-llama/Llama-3.3-70B-Instruct \
    --openai_temperature 0

python3 llm_evaluate_cli.py \
    --dimension unified \
    --prompt_strategy few-shot-cot \
    --data_path /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/342_triplets.csv \
    --commit_message_key gpt-4-0613_v1 \
    --commit_diff_key git_diff_u3 \
    --save_dir /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/llm_evaluated/Llama-3.3-70B-Instruct/v1_msg_v2 \
    --openai_model meta-llama/Llama-3.3-70B-Instruct \
    --openai_temperature 0

python3 llm_evaluate_cli.py \
    --dimension unified \
    --prompt_strategy few-shot-cot \
    --data_path /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/342_triplets.csv \
    --commit_message_key gpt-4-0613_v1 \
    --commit_diff_key git_diff_u3 \
    --save_dir /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/llm_evaluated/Llama-3.3-70B-Instruct/v1_msg_v3 \
    --openai_model meta-llama/Llama-3.3-70B-Instruct \
    --openai_temperature 0


python3 llm_evaluate_cli.py \
    --dimension unified \
    --prompt_strategy few-shot-cot \
    --data_path /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/342_triplets.csv \
    --commit_message_key gpt-4-0613_v2 \
    --commit_diff_key git_diff_u3 \
    --save_dir /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/llm_evaluated/Llama-3.3-70B-Instruct/v2_msg_v1 \
    --openai_model meta-llama/Llama-3.3-70B-Instruct \
    --openai_temperature 0

python3 llm_evaluate_cli.py \
    --dimension unified \
    --prompt_strategy few-shot-cot \
    --data_path /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/342_triplets.csv \
    --commit_message_key gpt-4-0613_v2 \
    --commit_diff_key git_diff_u3 \
    --save_dir /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/llm_evaluated/Llama-3.3-70B-Instruct/v2_msg_v2 \
    --openai_model meta-llama/Llama-3.3-70B-Instruct \
    --openai_temperature 0

python3 llm_evaluate_cli.py \
    --dimension unified \
    --prompt_strategy few-shot-cot \
    --data_path /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/342_triplets.csv \
    --commit_message_key gpt-4-0613_v2 \
    --commit_diff_key git_diff_u3 \
    --save_dir /opt/tiger/cmg_eval/RQs/RQ3/s2_disturb/llm_evaluated/Llama-3.3-70B-Instruct/v2_msg_v3 \
    --openai_model meta-llama/Llama-3.3-70B-Instruct \
    --openai_temperature 0