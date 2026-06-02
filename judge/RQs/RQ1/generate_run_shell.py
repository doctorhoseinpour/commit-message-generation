from pathlib import Path
from argparse import ArgumentParser

HEAD = """#!/bin/bash

SCRIPT_DIR=$(dirname "$(realpath "$0")")
LLMEVAL_DIR=$(dirname "$SCRIPT_DIR")
LLMEVAL_DIR=$(dirname "$LLMEVAL_DIR")

cd "$LLMEVAL_DIR"/cli || exit 1
echo "Running in llmeval directory: $(pwd)"

"""

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--llm",
        type=str,
        choices=[
            "gpt-4-0613",
            "Qwen/QwQ-32B",
            "meta-llama/Llama-3.3-70B-Instruct",
            "Qwen/Qwen2.5-72B-Instruct",
        ],
    )
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--commit_message_key", type=str)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    dimension = ["unified", "what", "why"]
    prompt_strategy = ["zero-shot-noncot", "few-shot-noncot", "zero-shot-cot", "few-shot-cot"]
    diff_keys = ["git_diff_u3"]
    versions = ["v1", "v2", "v3"]

    if "/" in args.llm:
        filename = f"run-{Path(args.llm).name}.sh"
    else:
        filename = f"run-{args.llm}.sh"

    with open(filename, "w") as f:
        f.write(HEAD)
        for dim in dimension:
            for strategy in prompt_strategy:
                for diff_key in diff_keys:
                    for version in versions:
                        save_path = (
                            Path(args.llm)
                            .joinpath(f"{dim}_{strategy}_{diff_key}_{version}")
                            .absolute()
                        )
                        cmd = f"python3 llm_evaluate_cli.py --dimension {dim} --prompt_strategy {strategy} --data_path {args.data_path} --commit_message_key {args.commit_message_key} --commit_diff_key {diff_key} --save_dir {save_path} --openai_model {args.llm} --openai_temperature {args.temperature}"
                        f.write(cmd + "\n")
