from pathlib import Path

from datasets import Dataset, concatenate_datasets

from cmeval.llm_metrics import OpenAIProcessor
from cmeval.llm_metrics.prompts import get_generate_prompt
from cmeval.pipelines import DatasetReader
from cmeval.config import GenerateConfig


class CommitMessageGeneratePipeline:
    def __init__(self, prompt_strategy: str, config: GenerateConfig):
        self.config = config
        self.prompt_strategy = prompt_strategy
        self.generator = OpenAIProcessor(self.config)

    def run(self, dataset: Dataset = None, save_df: bool = True) -> Dataset:
        if dataset is None:
            dataset = DatasetReader.read_from_path(self.config.data_path)

        if self.prompt_strategy == "random":
            dataset = self._random_strategy_run(dataset)
        else:
            prompt_settings = get_generate_prompt(self.prompt_strategy)
            dataset = self.generator.apply(dataset, *prompt_settings)

        if save_df:
            dataset_df = dataset.to_pandas()
            dataset_df.to_csv(
                Path(self.config.save_dir).joinpath("generated_commit_messages.csv"), index=False
            )
        return dataset

    def _random_strategy_run(self, dataset: Dataset) -> Dataset:
        proportions = [0.2, 0.4, 0.4]
        prompts = [
            get_generate_prompt("poor"),
            get_generate_prompt("noncot"),
            get_generate_prompt("cot"),
        ]

        total_samples = len(dataset)
        split_sizes = [int(p * total_samples) for p in proportions]

        # Distribute one extra sample to the first 'remainder' generators
        allocated = sum(split_sizes)
        remainder = total_samples - allocated
        for i in range(remainder):
            split_sizes[i % len(proportions)] += 1
        print(f"Split sizes per prompt strategy: {split_sizes}")

        start = 0
        generated_datasets = []
        for prompt, split_size in zip(prompts, split_sizes):
            end = start + split_size
            subset = dataset.select(range(start, end))
            generated_part = self.generator.apply(subset, *prompt)
            generated_datasets.append(generated_part)
            start = end

        final_dataset = concatenate_datasets(generated_datasets)
        return final_dataset
