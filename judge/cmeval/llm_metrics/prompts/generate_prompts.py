POOR_COT_PROMPT_TEMPLATE = """Write a low quality commit message for the given git diff.

## Response Format

Your response should be a valid JSON string containing one key: "Message". For example:

```json
{{
    "Message": your_message
}}
```

## Given diff:

```diff
{diff}
```

## Response (Let's think step by step and produce the final json string result):
"""

NONCOT_PROMPT_TEMPLATE = """You are a programmer who makes the following code changes. Please write a commit message for the code change:

## Given diff:

```diff
{diff}
```

## Response Format

Your response should be a valid JSON string containing one key: "Message". For example:

```json
{{
    "Message": your_message
}}
```

## Response (only the json string result):
"""


COT_PROMPT_TEMPLATE = """You are a programmer who makes the following code changes. Please write a commit message for the code change:

## Given diff:

```diff
{diff}
```

## Response Format

Your response should be a valid JSON string containing one key: "Message". For example:

```json
{{
    "Message": your_message
}}
```

## Response (Let's think step by step and produce the final json string result):
"""

GENERATE_PROMPT_TEMPLATE_CONFIG = {
    "poor": (POOR_COT_PROMPT_TEMPLATE, ["diff"], ["Message"]),
    "noncot": (NONCOT_PROMPT_TEMPLATE, ["diff"], ["Message"]),
    "cot": (COT_PROMPT_TEMPLATE, ["diff"], ["Message"]),
}


def get_generate_prompt(prompt_strategy: str) -> tuple[str, list[str], list[str]]:
    if prompt_strategy not in GENERATE_PROMPT_TEMPLATE_CONFIG:
        raise ValueError(
            f"Unknown prompt strategy for commit message generation: {prompt_strategy}"
        )
    prompt_template, input_keys, output_keys = GENERATE_PROMPT_TEMPLATE_CONFIG[prompt_strategy]
    return prompt_template, input_keys, output_keys
