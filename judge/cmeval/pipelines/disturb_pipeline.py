from pathlib import Path

from datasets import Dataset

from cmeval.llm_metrics import OpenAIProcessor
from cmeval.llm_metrics.prompts import get_disturb_prompt
from cmeval.pipelines import DatasetReader
from cmeval.config import BaseConfig


class CommitMessageDisturbPipeline:
    def __init__(self, config: BaseConfig):
        self.config = config
        self.generator = OpenAIProcessor(self.config)

    def run(self, dataset: Dataset = None, save_df: bool = True) -> Dataset:
        if dataset is None:
            dataset = DatasetReader.read_from_path(self.config.data_path)

        prompt_settings = get_disturb_prompt()
        dataset = self.generator.apply(dataset, *prompt_settings)

        if save_df:
            dataset_df = dataset.to_pandas()
            dataset_df.to_csv(
                Path(self.config.save_dir).joinpath("disturbed_commit_messages.csv"), index=False
            )
        return dataset
