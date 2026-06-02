import os
from dataclasses import dataclass, field
from pathlib import Path

import tyro


@dataclass
class BaseConfig:
    data_path: str
    commit_message_key: str
    commit_diff_key: str
    save_dir: str = "./cmeval_results"

    seed: int = 42
    verbose: bool = False
    num_processors: int = 8

    # vllm config
    openai_port: int = 8000
    openai_url: str = f"http://0.0.0.0:8000/v1"
    openai_apikey: str = "abc123"
    openai_model: str = "Qwen/QwQ-32B"
    openai_max_tokens: int = 8192
    openai_temperature: float = 0.0
    openai_top_p: float = 0.5

    @property
    def openai_model_name(self) -> str:
        if os.path.exists(self.openai_model):
            return Path(self.openai_model).name
        else:
            return self.openai_model

    def self_check(self):
        if not os.path.exists(self.data_path):
            raise ValueError(f"Data path {self.data_path} does not exist")
        if not os.path.exists(self.save_dir):
            Path(self.save_dir).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def from_cli():
        config = tyro.cli(BaseConfig, args=None)
        config.self_check()
        return config


@dataclass
class EvalConfig(BaseConfig):
    dimension: str = "unified"
    prompt_strategy: str = "few-shot-cot"

    @staticmethod
    def from_cli():
        config = tyro.cli(EvalConfig, args=None)
        config.self_check()
        if config.dimension not in ["what", "why", "unified"]:
            raise ValueError(f"Invalid dimension: {config.dimension}")
        if config.prompt_strategy not in [
            "zero-shot-noncot",
            "zero-shot-cot",
            "few-shot-noncot",
            "few-shot-cot",
        ]:
            raise ValueError(f"Invalid prompt strategy: {config.prompt_strategy}")
        return config


@dataclass
class GenerateConfig(BaseConfig):
    prompt_strategy: str = "random"

    @staticmethod
    def from_cli():
        config = tyro.cli(EvalConfig, args=None)
        config.self_check()
        if config.prompt_strategy not in [
            "random",
            "poor",
            "noncot",
            "cot",
        ]:
            raise ValueError(f"Invalid prompt strategy: {config.prompt_strategy}")
        return config
