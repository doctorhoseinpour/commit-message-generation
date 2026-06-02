from .what_prompts import (
    WHAT_EVALUTE_PROMPT_TEMPLATE_ZERO_SHOT_NONCOT,
    WHAT_EVALUTE_PROMPT_TEMPLATE_ZERO_SHOT_COT,
    WHAT_EVALUTE_PROMPT_TEMPLATE_FEW_SHOT_COT,
    WHAT_EVALUTE_PROMPT_TEMPLATE_FEW_SHOT_NONCOT,
)
from .why_prompts import (
    WHY_EVALUTE_PROMPT_TEMPLATE_ZERO_SHOT_NONCOT,
    WHY_EVALUTE_PROMPT_TEMPLATE_ZERO_SHOT_COT,
    WHY_EVALUTE_PROMPT_TEMPLATE_FEW_SHOT_COT,
    WHY_EVALUTE_PROMPT_TEMPLATE_FEW_SHOT_NONCOT,
)
from .unified_prompts import (
    UNIFIED_EVALUTE_PROMPT_TEMPLATE_ZERO_SHOT_NONCOT,
    UNIFIED_EVALUTE_PROMPT_TEMPLATE_ZERO_SHOT_COT,
    UNIFIED_EVALUTE_PROMPT_TEMPLATE_FEW_SHOT_COT,
    UNIFIED_EVALUTE_PROMPT_TEMPLATE_FEW_SHOT_NONCOT,
)
from .disturb_prompts import get_disturb_prompt
from .generate_prompts import get_generate_prompt


_EVALUATION_PROMPT_CONFIG = {
    "what": {
        "zero-shot-noncot": (
            WHAT_EVALUTE_PROMPT_TEMPLATE_ZERO_SHOT_NONCOT,
            ["diff", "message"],
            ["Score"],
        ),
        "few-shot-noncot": (
            WHAT_EVALUTE_PROMPT_TEMPLATE_FEW_SHOT_NONCOT,
            ["diff", "message"],
            ["Score"],
        ),
        "zero-shot-cot": (
            WHAT_EVALUTE_PROMPT_TEMPLATE_ZERO_SHOT_COT,
            ["diff", "message"],
            ["Reason", "Score"],
        ),
        "few-shot-cot": (
            WHAT_EVALUTE_PROMPT_TEMPLATE_FEW_SHOT_COT,
            ["diff", "message"],
            ["Reason", "Score"],
        ),
    },
    "why": {
        "zero-shot-noncot": (
            WHY_EVALUTE_PROMPT_TEMPLATE_ZERO_SHOT_NONCOT,
            ["diff", "message"],
            ["Score"],
        ),
        "few-shot-noncot": (
            WHY_EVALUTE_PROMPT_TEMPLATE_FEW_SHOT_NONCOT,
            ["diff", "message"],
            ["Score"],
        ),
        "zero-shot-cot": (
            WHY_EVALUTE_PROMPT_TEMPLATE_ZERO_SHOT_COT,
            ["diff", "message"],
            ["Reason", "Score"],
        ),
        "few-shot-cot": (
            WHY_EVALUTE_PROMPT_TEMPLATE_FEW_SHOT_COT,
            ["diff", "message"],
            ["Reason", "Score"],
        ),
    },
    "unified": {
        "zero-shot-noncot": (
            UNIFIED_EVALUTE_PROMPT_TEMPLATE_ZERO_SHOT_NONCOT,
            ["diff", "message"],
            ["What", "Why"],
        ),
        "few-shot-noncot": (
            UNIFIED_EVALUTE_PROMPT_TEMPLATE_FEW_SHOT_NONCOT,
            ["diff", "message"],
            ["What", "Why"],
        ),
        "zero-shot-cot": (
            UNIFIED_EVALUTE_PROMPT_TEMPLATE_ZERO_SHOT_COT,
            ["diff", "message"],
            ["What", "Why"],
        ),
        "few-shot-cot": (
            UNIFIED_EVALUTE_PROMPT_TEMPLATE_FEW_SHOT_COT,
            ["diff", "message"],
            ["What", "Why"],
        ),
    },
}


def get_evaluation_prompt(
    evaluate_metric: str, prompt_strategy: str = "few-shot-cot"
) -> tuple[str, list[str], list[str]]:
    evaluate_metric = evaluate_metric.lower()
    if evaluate_metric not in _EVALUATION_PROMPT_CONFIG:
        raise NotImplementedError(
            f"Not implemented evaluation metric prompt for: {evaluate_metric}"
        )
    if prompt_strategy not in _EVALUATION_PROMPT_CONFIG[evaluate_metric]:
        raise NotImplementedError(
            f"Not implemented evaluation prompt strategy: {prompt_strategy} for {evaluate_metric}"
        )
    prompt_template, input_keys, output_keys = _EVALUATION_PROMPT_CONFIG[evaluate_metric][
        prompt_strategy
    ]
    return prompt_template, input_keys, output_keys


__all__ = [
    "get_disturb_prompt",
    "get_generate_prompt",
    "get_evaluation_prompt",
]
