import re
import json
from abc import ABC, abstractmethod

import requests
from datasets import Dataset
from openai import OpenAI

from cmeval.config import BaseConfig


class BaseProcessor(ABC):
    def __init__(self, config: BaseConfig) -> None:
        super().__init__()
        self.config = config
        self.max_proc_num = config.num_processors

    @abstractmethod
    def _apply_example(
        self,
        example,
        prompt_template: str,
        prompt_required_keys: list[str],
        response_required_keys: list[str],
    ) -> dict:
        """
        Apply processor logic to a single example and return the modified example.
        The modified example should include any new fields that need to be added.
        """
        raise NotImplementedError

    def apply(
        self,
        dataset: Dataset,
        prompt_template: str,
        prompt_required_keys: list[str] = None,
        response_required_keys: list[str] = None,
    ) -> Dataset:
        """
        Apply the processor to the dataset, adding new fields without removing existing columns.
        """
        prompt_required_keys = prompt_required_keys if prompt_required_keys is not None else []
        response_required_keys = (
            response_required_keys if response_required_keys is not None else []
        )
        dataset = dataset.map(
            lambda example: self._apply_example(
                example,
                prompt_template=prompt_template,
                prompt_required_keys=prompt_required_keys,
                response_required_keys=response_required_keys,
            ),
            num_proc=self.max_proc_num,
            desc=self.__class__.__name__,
        )
        for key in response_required_keys:
            dataset = dataset.filter(
                lambda x: x[f"{self.config.openai_model_name}_{key}"] is not None
            )
        return dataset


class OpenAIProcessor(BaseProcessor):
    def __init__(self, config: BaseConfig) -> None:
        super().__init__(config)
        self.openai_client = None
        if self.config.openai_url.startswith("http://0.0.0.0"):
            # if we are using the vllm service locally,
            # we can set parallelism to 8
            self.max_proc_num = 16
        else:
            # if we are using the online openai service,
            # we should set parallelism to 2 to avoid rate limit
            self.max_proc_num = 4

    def _setup_openai_client(self):
        self.openai_client = OpenAI(
            base_url=self.config.openai_url, api_key=self.config.openai_apikey
        )

    def get_model_response(self, prompt) -> dict:
        if self.openai_client is None:
            self._setup_openai_client()

        try:
            completion = self.openai_client.chat.completions.create(
                model=self.config.openai_model,
                messages=[
                    {"role": "user", "content": prompt},
                ],
                temperature=self.config.openai_temperature,
                top_p=self.config.openai_top_p,
                max_tokens=self.config.openai_max_tokens,
            )
            return completion.choices[0].message.content
        except Exception as e:
            print(f"An error occurred during {self.__class__.__name__}.get_model_response: {e}")
            return None

    def parse_model_response(self, response: str, required_keys: list[str]) -> dict:
        if response is None:
            return None

        data = None
        # response is already a json string
        try:
            data = json.loads(response)
        except Exception:
            pass

        # reposonse is a json string in a code block
        if data is None:
            try:
                match = re.search(r"```json\s*(\{.*?\})\s*```", response, re.DOTALL)
                if match:
                    json_str = match.group(1)
                    data = json.loads(json_str)
            except Exception:
                pass

        # we failed to parse the response into a json object
        if data is None:
            return None

        # check if the response contains all the required keys
        assert isinstance(data, dict)
        for key in required_keys:
            if key not in data:
                return None

        return data

    def _apply_example(
        self,
        example,
        prompt_template: str,
        prompt_required_keys: list[str],
        response_required_keys: list[str],
    ) -> dict:
        """
        Apply the processor to a single example, adding new fields without removing existing columns.
        """
        example_data = {}
        for key in prompt_required_keys:
            if key == "diff":
                example_data[key] = example[self.config.commit_diff_key]
            elif key == "message":
                example_data[key] = example[self.config.commit_message_key]
            else:
                example_data[key] = example[key]
        if example_data:
            prompt = prompt_template.format(**example_data)
        else:
            prompt = prompt_template

        raw_reponse = self.get_model_response(prompt)
        if self.config.verbose:
            print(prompt)
            print(raw_reponse)
            print("=" * 30)

        json_reponse = self.parse_model_response(raw_reponse, response_required_keys)
        for key in response_required_keys:
            save_key = f"{self.config.openai_model}_{key}"
            if json_reponse is None:
                example[save_key] = None
            else:
                example[save_key] = json_reponse[key]

        if json_reponse is None:
            example[f"{self.config.openai_model}_raw_response"] = None
        else:
            example[f"{self.config.openai_model}_raw_response"] = raw_reponse
        example[f"{self.config.openai_model}_prompt"] = prompt

        return example
