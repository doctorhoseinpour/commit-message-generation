from pathlib import Path

import pandas as pd
from datasets import Dataset

from cmeval.llm_metrics import OpenAIProcessor
from cmeval.llm_metrics.prompts import get_evaluation_prompt
from cmeval.pipelines import DatasetReader
from cmeval.config import EvalConfig


class CommitMessageEvaluatePipeline:
    def __init__(self, config: EvalConfig):
        self.dimension = config.dimension
        self.prompt_strategy = config.prompt_strategy
        self.config = config
        self.generator = OpenAIProcessor(self.config)

    def run(
        self,
        dataset: Dataset = None,
        save_df: bool = True,
        save_to: str = "evaluated_commit_messages.csv",
    ) -> Dataset:
        if dataset is None:
            dataset = DatasetReader.read_from_path(self.config.data_path)

        prompt_settings = get_evaluation_prompt(self.dimension, self.prompt_strategy)
        dataset = self.generator.apply(dataset, *prompt_settings)

        if save_df:
            dataset_df = dataset.to_pandas()
            dataset_df.to_csv(Path(self.config.save_dir).joinpath(save_to), index=False)
        return dataset
