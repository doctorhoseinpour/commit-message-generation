PROMPT_TEMPLATE = """Please generate two versions of the given commit message that are semantically similar but expressed differently. Use synonyms and vary the sentence structure while maintaining the original meaning.

## Response Format:
Your response should be a valid JSON string containing the keys 'v1' and 'v2', for example:

```json
{{
    "v1": "message1",
    "v2": "message2"
}}
```
Here, "message1" and "message2" should be the two versions of the commit message.

## Input

### The Given Git Diff:
```diff
{diff}
```

### The Given Commit Message:
```plaintext
{message}
```

## Response (only the json string):
"""


def get_disturb_prompt() -> tuple[str, list[str], list[str]]:
    input_keys = ["diff", "message"]
    output_keys = ["v1", "v2"]
    return PROMPT_TEMPLATE, input_keys, output_keys
