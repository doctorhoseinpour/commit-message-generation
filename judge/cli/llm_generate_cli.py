from pathlib import Path

from datasets import concatenate_datasets

from cmeval.pipelines import CommitMessageGeneratePipeline, DatasetReader
from cmeval.config import GenerateConfig


def generate_for_rq2(config: GenerateConfig):
    config1 = GenerateConfig(
        data_path=config.data_path,
        commit_message_key=None,  # we don't need this for commit message generation
        commit_diff_key=config.commit_diff_key,
        save_dir=config.save_dir,
        openai_model="gpt-4-0613",
        openai_url="https://api.openai.com/v1",
        openai_apikey="your key",
        # for generation task, we want the model to generate more diverse commit messages
        openai_temperature=0.7,
        openai_top_p=0.9,
    )
    dataset = DatasetReader.read_from_path(config.data_path)

    # Calculate the size of each split
    total_samples = len(dataset)
    split_size = total_samples // 3
    remainder = total_samples % 3

    # Create indices for the splits
    # The first split will have an extra sample if there's a remainder
    split1_end = split_size + (1 if remainder > 0 else 0)
    split2_end = split1_end + split_size + (1 if remainder > 1 else 0)
    split3_end = split2_end + split_size

    # Select the subsets using select
    part1 = dataset.select(range(0, split1_end))
    part2 = dataset.select(range(split1_end, split2_end))
    part3 = dataset.select(range(split2_end, split3_end))
    print("part1:", len(part1), "part2:", len(part2), "part3:", len(part3))

    # use GPT4 to generate part1
    pipe1 = CommitMessageGeneratePipeline("random", config1)
    part1_generated = pipe1.run(part1)

    config2 = GenerateConfig(
        data_path=config.data_path,
        commit_message_key=None,  # we don't need this for commit message generation
        commit_diff_key=config.commit_diff_key,
        save_dir=config.save_dir,
        openai_url="your openai server url",
        openai_apikey="your key",
        openai_model="meta-llama/Llama-3.3-70B-Instruct",
        openai_max_tokens=4096,
        # for generation task, we want the model to generate more diverse commit messages
        openai_temperature=0.7,
        openai_top_p=0.9,
    )
    pipe2 = CommitMessageGeneratePipeline("random", config2)
    part2_generated = pipe2.run(part2)

    config3 = GenerateConfig(
        data_path=config.data_path,
        commit_message_key=None,  # we don't need this for commit message generation
        commit_diff_key=config.commit_diff_key,
        save_dir=config.save_dir,
        openai_url="your openai server url",
        openai_apikey="your key",
        openai_model="Qwen/Qwen2.5-14B-Instruct",
        openai_max_tokens=4096,
        # for generation task, we want the model to generate more diverse commit messages
        openai_temperature=0.7,
        openai_top_p=0.9,
    )
    pipe3 = CommitMessageGeneratePipeline("random", config3)
    part3_generated = pipe3.run(part3)

    final_dataset = concatenate_datasets([part1_generated, part2_generated, part3_generated])

    # Convert to pandas DataFrame and save as CSV
    dataset_df = final_dataset.to_pandas()
    output_path = Path(config.save_dir).joinpath("result.csv")
    dataset_df.to_csv(str(output_path), index=False)

    print(part1, part2, part3)


if __name__ == "__main__":
    config = GenerateConfig.from_cli()
    if config.prompt_strategy == "random":
        generate_for_rq2(config)
    else:
        pipeline = CommitMessageGeneratePipeline(config)
        dataset = pipeline.run(save_df=True)
