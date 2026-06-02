import os
from pathlib import Path
from typing import Union, List, Dict
import pandas as pd
from datasets import Dataset
from .config import EvalConfig
from .pipelines.evaluate_pipeline import CommitMessageEvaluatePipeline
from .pipelines import DatasetReader


def evaluate_commits(
    data: Union[str, pd.DataFrame, List[Dict[str, str]]],
    commit_message_key: str,
    commit_diff_key: str,
    openai_model: str,
    openai_apikey: str,
    num_runs: int = 1,
    openai_url: str = "https://api.openai.com/v1",
    openai_temperature: float = 0.25,
    **config_kwargs,
) -> dict:
    config = EvalConfig(
        data_path=None,
        commit_message_key=commit_message_key,
        commit_diff_key=commit_diff_key,
        openai_model=openai_model,
        openai_url=openai_url,
        openai_apikey=openai_apikey,
        openai_temperature=openai_temperature,
    )
    if not os.path.exists(config.save_dir):
        Path(config.save_dir).mkdir(parents=True, exist_ok=True)
    for k, v in config_kwargs.items():
        if hasattr(config, k):
            setattr(config, k, v)

    if isinstance(data, str):
        dataset = DatasetReader.read_from_path(Path(data))
    elif isinstance(data, pd.DataFrame):
        dataset = Dataset.from_pandas(data)
    elif isinstance(data, list):
        dataset = Dataset.from_list(data)
    else:
        raise ValueError("Unsupported input type")

    def add_id(example, idx):
        example["_id"] = idx + 1
        return example

    dataset = dataset.map(add_id, with_indices=True)
    original_ids = [item["_id"] for item in dataset]
    id_what_scores = {_id: [] for _id in original_ids}
    id_why_scores = {_id: [] for _id in original_ids}

    import datasets

    datasets.disable_caching()

    for idx in range(num_runs):
        pipeline = CommitMessageEvaluatePipeline(config)
        pipeline.run(dataset, save_df=True, save_to=f"evaluated_run{idx}.csv")
        df = pd.read_csv(os.path.join(config.save_dir, f"evaluated_run{idx}.csv"))

        for _, row in df.iterrows():
            _id = row["_id"]
            id_what_scores[_id].append(row[f"{config.openai_model}_What"])
            id_why_scores[_id].append(row[f"{config.openai_model}_Why"])

    what_avg_dict = {
        id_: (sum(scores) / len(scores) if scores else None)
        for id_, scores in id_what_scores.items()
    }
    why_avg_dict = {
        id_: (sum(scores) / len(scores) if scores else None)
        for id_, scores in id_why_scores.items()
    }

    what_avg_list = [what_avg_dict.get(id_, None) for id_ in original_ids]
    why_avg_list = [why_avg_dict.get(id_, None) for id_ in original_ids]

    return (what_avg_list, why_avg_list)
