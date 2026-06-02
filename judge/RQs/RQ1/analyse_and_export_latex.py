import os
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from tqdm import tqdm
from collections import defaultdict

DATASET_PATH = "/opt/tiger/cmg_eval/datasets/commits.csv"


def get_unique_score_pairs(df, unique_key, score_key) -> dict[str, float]:
    results = {}
    for _, row in df.iterrows():
        hashkey = row[unique_key]
        score = float(row[score_key])
        results[hashkey] = score
    return results


def match_pair_by_unique_id(
    human_df, human_key, model_df, model_key, unique_by: str = "hash"
) -> tuple[list[float], list[float]]:
    assert human_key in human_df.columns, f"{human_key} not in human df: {human_df.columns}"
    assert model_key in model_df.columns, f"{model_key} not in model df: {model_df.columns}"
    assert len(set(human_df[unique_by])) == len(human_df), f"{unique_by} not unique in human df"
    assert len(set(model_df[unique_by])) == len(model_df), f"{unique_by} not unique in model df"

    human_hash_score_pairs = get_unique_score_pairs(human_df, unique_by, human_key)
    model_hash_score_pairs = get_unique_score_pairs(model_df, unique_by, model_key)
    common_keys = set(human_hash_score_pairs.keys()) & set(model_hash_score_pairs.keys())
    human_score, model_score = [], []
    for key in common_keys:
        human_score.append(human_hash_score_pairs[key])
        model_score.append(model_hash_score_pairs[key])
    return human_score, model_score


def kendall_correlation(human_df, human_key, model_df, model_key, unique_by: str = "hash") -> float:
    human_score, model_score = match_pair_by_unique_id(
        human_df, human_key, model_df, model_key, unique_by
    )
    kendall_coefficient, kendall_p_value = kendalltau(human_score, model_score)
    return kendall_coefficient


def spearman_correlation(
    human_df, human_key, model_df, model_key, unique_by: str = "hash"
) -> float:
    human_score, model_score = match_pair_by_unique_id(
        human_df, human_key, model_df, model_key, unique_by
    )
    spearman_corr, spearman_p_value = spearmanr(human_score, model_score)
    return spearman_corr


def infer_task_strategy(task: str):
    if "few-shot-noncot" in task:
        return "Few-shot"
    elif "zero-shot-cot" in task:
        return "CoT"
    elif "few-shot-cot" in task:
        return "Few-shot+CoT"
    elif "zero-shot-noncot" in task:
        return "Zero-shot"
    else:
        raise ValueError(f"Unknown task: {task}")


def export_avg_df(df, save: str):
    dataset = pd.read_csv(DATASET_PATH)
    dataset = dataset[
        ["hash", "developer_message", "human_what_on_dev", "human_why_on_dev", "git_diff_u3"]
    ]
    dataset = pd.merge(dataset, df, on="hash", how="right")
    dataset.to_csv(save, index=False)


def collect_data(llm):
    basellm_name = llm
    if "/" in basellm_name:
        basellm_name = basellm_name.split("/")[-1]
    if not os.path.exists("exported"):
        os.mkdir("exported")
    baseline = pd.read_csv(DATASET_PATH)
    results = os.listdir(llm)
    results = [result[:-3] for result in results]
    tasks = set(results)

    unified_results = defaultdict(dict)
    independent_results = defaultdict(dict)

    for task in tqdm(tasks):
        avg_df = None
        avg_what_columns = []
        avg_why_columns = []

        for version in ["_v1", "_v2", "_v3"]:
            df = pd.read_csv(f"{llm}/{task}{version}/evaluated_commit_messages.csv")

            rename_map = {}
            if "what" in task:
                selected_columns = ["hash", f"{llm}_Score"]
                rename_map[f"{llm}_Score"] = f"{llm}_What{version}"
                avg_what_columns.append(f"{llm}_What{version}")
            elif "why" in task:
                selected_columns = ["hash", f"{llm}_Score"]
                rename_map[f"{llm}_Score"] = f"{llm}_Why{version}"
                avg_why_columns.append(f"{llm}_Why{version}")
            elif "unified" in task:
                selected_columns = ["hash", f"{llm}_What", f"{llm}_Why"]
                rename_map[f"{llm}_What"] = f"{llm}_What{version}"
                rename_map[f"{llm}_Why"] = f"{llm}_Why{version}"
                avg_what_columns.append(f"{llm}_What{version}")
                avg_why_columns.append(f"{llm}_Why{version}")
            else:
                raise ValueError

            df = df[selected_columns]
            df = df.rename(columns=rename_map)

            if avg_df is None:
                avg_df = df
            else:
                avg_df = pd.merge(avg_df, df, on="hash", how="outer")

        if avg_what_columns:
            avg_df["aveaged_what"] = avg_df[avg_what_columns].mean(axis=1)
            if "unified" in task:
                unified_results[infer_task_strategy(task)]["what_spearman"] = spearman_correlation(
                    baseline, "human_what_on_dev", avg_df, "aveaged_what"
                )
                unified_results[infer_task_strategy(task)]["what_kendall"] = kendall_correlation(
                    baseline, "human_what_on_dev", avg_df, "aveaged_what"
                )
                export_avg_df(
                    avg_df, f"exported/{basellm_name}:{infer_task_strategy(task)}+unified.csv"
                )
            else:
                independent_results[infer_task_strategy(task)]["what_spearman"] = (
                    spearman_correlation(baseline, "human_what_on_dev", avg_df, "aveaged_what")
                )
                independent_results[infer_task_strategy(task)]["what_kendall"] = (
                    kendall_correlation(baseline, "human_what_on_dev", avg_df, "aveaged_what")
                )
                export_avg_df(
                    avg_df, f"exported/{basellm_name}:{infer_task_strategy(task)}+seperate-what.csv"
                )

        if avg_why_columns:
            avg_df["aveaged_why"] = avg_df[avg_why_columns].mean(axis=1)
            if "unified" in task:
                unified_results[infer_task_strategy(task)]["why_spearman"] = spearman_correlation(
                    baseline, "human_why_on_dev", avg_df, "aveaged_why"
                )
                unified_results[infer_task_strategy(task)]["why_kendall"] = kendall_correlation(
                    baseline, "human_why_on_dev", avg_df, "aveaged_why"
                )
                export_avg_df(
                    avg_df, f"exported/{basellm_name}:{infer_task_strategy(task)}+unified.csv"
                )
            else:
                independent_results[infer_task_strategy(task)]["why_spearman"] = (
                    spearman_correlation(baseline, "human_why_on_dev", avg_df, "aveaged_why")
                )
                independent_results[infer_task_strategy(task)]["why_kendall"] = kendall_correlation(
                    baseline, "human_why_on_dev", avg_df, "aveaged_why"
                )
                export_avg_df(
                    avg_df, f"exported/{basellm_name}:{infer_task_strategy(task)}+seperate+why.csv"
                )
    return independent_results, unified_results


def generate_latex_table(ind_data, uni_data):
    """
    Generate a LaTeX table showing correlation scores between LLM-generated and human evaluations.

    Parameters:
    - ind_data: Dictionary containing the independent (separate) evaluation data
    - uni_data: Dictionary containing the unified evaluation data

    Returns:
    - String containing the complete LaTeX table
    """

    def format_value(value, is_best):
        if value is None:
            return "-"
        if is_best:
            return f"\\textbf{{{value:.2f}}}"
        return f"{value:.2f}"

    latex_table = """\\begin{table*}[h]
\\centering
\\caption{Correlation between LLM-generated and Human Evaluation Scores}
\\setlength{\\tabcolsep}{5pt} 
\\small
\\label{tab:rq1}
\\begin{tabular}{p{3cm}p{2cm}cccccccc}
\\toprule
\\multirow{2}{*}{\\textbf{Model}} & \\multirow{2}{*}{\\textbf{Strategy}} & \\multicolumn{2}{c}{\\textbf{What  (Separate)}} & \\multicolumn{2}{c}{\\textbf{Why (Separate)}} & \\multicolumn{2}{c}{\\textbf{What (Unified)}} & \\multicolumn{2}{c}{\\textbf{Why (Unified)}} \\\\
\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8} \\cmidrule(lr){9-10}
& & Spearman & Kendall & Spearman & Kendall & Spearman & Kendall & Spearman & Kendall \\\\
\\midrule"""

    strategies = ["Zero-shot", "CoT", "Few-shot", "Few-shot+CoT"]

    for model_name, model_ind_data in ind_data.items():
        model_uni_data = uni_data[model_name]

        best_what_sep_spearman = max(
            [
                model_ind_data.get(strategy, {}).get("what_spearman", 0)
                for strategy in strategies
                if strategy in model_ind_data and "what_spearman" in model_ind_data[strategy]
            ],
            default=None,
        )
        best_what_sep_kendall = max(
            [
                model_ind_data.get(strategy, {}).get("what_kendall", 0)
                for strategy in strategies
                if strategy in model_ind_data and "what_kendall" in model_ind_data[strategy]
            ],
            default=None,
        )
        best_why_sep_spearman = max(
            [
                model_ind_data.get(strategy, {}).get("why_spearman", 0)
                for strategy in strategies
                if strategy in model_ind_data and "why_spearman" in model_ind_data[strategy]
            ],
            default=None,
        )
        best_why_sep_kendall = max(
            [
                model_ind_data.get(strategy, {}).get("why_kendall", 0)
                for strategy in strategies
                if strategy in model_ind_data and "why_kendall" in model_ind_data[strategy]
            ],
            default=None,
        )

        best_what_uni_spearman = max(
            [
                model_uni_data.get(strategy, {}).get("what_spearman", 0)
                for strategy in strategies
                if strategy in model_uni_data and "what_spearman" in model_uni_data[strategy]
            ],
            default=None,
        )
        best_what_uni_kendall = max(
            [
                model_uni_data.get(strategy, {}).get("what_kendall", 0)
                for strategy in strategies
                if strategy in model_uni_data and "what_kendall" in model_uni_data[strategy]
            ],
            default=None,
        )
        best_why_uni_spearman = max(
            [
                model_uni_data.get(strategy, {}).get("why_spearman", 0)
                for strategy in strategies
                if strategy in model_uni_data and "why_spearman" in model_uni_data[strategy]
            ],
            default=None,
        )
        best_why_uni_kendall = max(
            [
                model_uni_data.get(strategy, {}).get("why_kendall", 0)
                for strategy in strategies
                if strategy in model_uni_data and "why_kendall" in model_uni_data[strategy]
            ],
            default=None,
        )

        latex_table += f"\n\\multirow{{4}}{{*}}{{{model_name}}} "

        for i, strategy in enumerate(strategies):
            what_sep_spearman = model_ind_data.get(strategy, {}).get("what_spearman")
            what_sep_kendall = model_ind_data.get(strategy, {}).get("what_kendall")
            why_sep_spearman = model_ind_data.get(strategy, {}).get("why_spearman")
            why_sep_kendall = model_ind_data.get(strategy, {}).get("why_kendall")

            what_uni_spearman = model_uni_data.get(strategy, {}).get("what_spearman")
            what_uni_kendall = model_uni_data.get(strategy, {}).get("what_kendall")
            why_uni_spearman = model_uni_data.get(strategy, {}).get("why_spearman")
            why_uni_kendall = model_uni_data.get(strategy, {}).get("why_kendall")

            row = f"& {strategy} & "

            row += (
                format_value(
                    what_sep_spearman,
                    what_sep_spearman == best_what_sep_spearman and what_sep_spearman is not None,
                )
                + " & "
            )
            row += (
                format_value(
                    what_sep_kendall,
                    what_sep_kendall == best_what_sep_kendall and what_sep_kendall is not None,
                )
                + " & "
            )
            row += (
                format_value(
                    why_sep_spearman,
                    why_sep_spearman == best_why_sep_spearman and why_sep_spearman is not None,
                )
                + " & "
            )
            row += (
                format_value(
                    why_sep_kendall,
                    why_sep_kendall == best_why_sep_kendall and why_sep_kendall is not None,
                )
                + " & "
            )
            row += (
                format_value(
                    what_uni_spearman,
                    what_uni_spearman == best_what_uni_spearman and what_uni_spearman is not None,
                )
                + " & "
            )
            row += (
                format_value(
                    what_uni_kendall,
                    what_uni_kendall == best_what_uni_kendall and what_uni_kendall is not None,
                )
                + " & "
            )
            row += (
                format_value(
                    why_uni_spearman,
                    why_uni_spearman == best_why_uni_spearman and why_uni_spearman is not None,
                )
                + " & "
            )
            row += (
                format_value(
                    why_uni_kendall,
                    why_uni_kendall == best_why_uni_kendall and why_uni_kendall is not None,
                )
                + " \\\\"
            )

            latex_table += row + "\n"

        if model_name != list(ind_data.keys())[-1]:
            latex_table += "\\midrule\n"

    latex_table += """\\bottomrule
\\end{tabular}
\\end{table*}"""

    return latex_table


if __name__ == "__main__":
    gpt4_seperate, gpt4_unified = collect_data("gpt-4-0613")
    qwq_seperate, qwq_unified = collect_data("Qwen/QwQ-32B")
    qwen_seperate, qwen_unified = collect_data("Qwen/Qwen2.5-72B-Instruct")
    llama_separate, llama_unified = collect_data("meta-llama/Llama-3.3-70B-Instruct")

    separate_data = {
        "GPT4": gpt4_seperate,
        "QwQ-32B": qwq_seperate,
        "Llama-3.3-70B-Instruct": llama_separate,
        "Qwen2.5-72B-Instruct": qwen_seperate,
    }

    unified_data = {
        "GPT4": gpt4_unified,
        "QwQ-32B": qwq_unified,
        "Llama-3.3-70B-Instruct": llama_unified,
        "Qwen2.5-72B-Instruct": qwen_unified,
    }

    with open("rq1_table.tex", "w") as f:
        f.write(generate_latex_table(separate_data, unified_data))
