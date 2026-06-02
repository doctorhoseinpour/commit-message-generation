import os
from pathlib import Path
from collections import defaultdict
from itertools import chain

import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr
from tabulate import tabulate
import matplotlib.pyplot as plt

LLM_METRICS_RESULT_DIR = "llm_evaluated"
AUTOM_METRICS_RESULT_DIR = "auto_evaluated"
DATASET_PATH = "/opt/tiger/cmg_eval/datasets/commits.csv"

AUTO_METRICS = [
    "BLEU",
    "METEOR",
    "ROUGE-L",
    "CIDEr",
    "BERTScore",
    "SentenceBERTScore",
]


def get_llm_metrics():
    versions = ["v1", "v2", "v3"]
    all_dfs = []
    what_columns = []
    why_columns = []

    for version in versions:
        llm_metrics_df_path = (
            Path(LLM_METRICS_RESULT_DIR) / version / "evaluated_commit_messages.csv"
        )
        if not llm_metrics_df_path.exists():
            raise FileNotFoundError(f"{llm_metrics_df_path} not found")

        llm_metrics_df = pd.read_csv(llm_metrics_df_path)
        llm_metrics_df = llm_metrics_df[["hash", "gpt-4-0613_What", "gpt-4-0613_Why"]]
        llm_metrics_df.rename(
            columns={"gpt-4-0613_What": f"{version}_What", "gpt-4-0613_Why": f"{version}_Why"},
            inplace=True,
        )

        what_columns.append(f"{version}_What")
        why_columns.append(f"{version}_Why")
        all_dfs.append(llm_metrics_df)

    merged_df = None
    for df in all_dfs:
        if merged_df is None:
            merged_df = df
        else:
            merged_df = pd.merge(merged_df, df, on="hash", how="outer")

    merged_df["GPT4-what"] = merged_df[what_columns].mean(axis=1)
    merged_df["GPT4-why"] = merged_df[why_columns].mean(axis=1)

    merged_df.drop(columns=what_columns + why_columns, inplace=True)
    return merged_df


def get_auto_metrics():
    df = pd.read_csv(Path(AUTOM_METRICS_RESULT_DIR) / "evaluated_commit_messages.csv")
    if "METEOR_details" in df.columns:
        df = df[["hash"] + AUTO_METRICS + ["METEOR_details"]]
    else:
        df = df[["hash"] + AUTO_METRICS]
    return df


def plot_scatter(metric, metric_score, human_what_score, human_why_score, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))  # 2 rows, 2 columns
    axes = axes.flatten()

    # Plot for each category
    categories = [("what", human_what_score), ("why", human_why_score)]
    for i, (category, human_score) in enumerate(categories):
        axes[i].scatter(metric_score, human_score, alpha=0.6)
        axes[i].set_title(f"{metric} vs human_{category}")
        axes[i].set_xlabel(f"{metric}")
        axes[i].set_ylabel(f"human_{category}")

    # Saving the plot
    plt.tight_layout()
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"{metric}_scatter_plots.png"))
    plt.close()


def is_highest(results, metric, correlation_type, metric_group):
    current_value = results[metric][correlation_type]
    for other_metric in metric_group:
        if other_metric in results and results[other_metric][correlation_type] > current_value:
            return False
    return True


def export_to_latex(results, output_file="results_latex.tex"):
    latex_table = r"""\begin{table}[!b]
\robustify\bfseries
\centering
\sisetup{
    group-digits=false,
    group-minimum-digits=4,
    table-format=0.3,
    mode=text,
    round-mode=places,
    round-precision=2,
    detect-weight=true, 
    detect-family=true
}
\caption{Correlation between Different Evaluation Metrics and Human Judgments}
\label{tab:metrics_comparison}
\begin{tabular}{p{2cm}
                S
                S
                S
                S}
\toprule
\multirow{2}{*}{\textbf{Metrics}} & \multicolumn{2}{c}{\textbf{What Dimension}} & \multicolumn{2}{c}{\textbf{Why Dimension}} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
& {Spearman} & {Kendall} & {Spearman} & {Kendall} \\
\midrule
"""

    textual_metrics = ["BLEU", "ROUGE-L", "METEOR", "CIDEr"]
    semantic_metrics = ["BERTScore", "SentenceBERTScore"]

    latex_table += r"\multicolumn{5}{l}{\textit{Textual-Similarity Metrics}} \\" + "\n"
    latex_table += r"\midrule" + "\n"

    for metric in textual_metrics:
        if metric in results:
            spearman_what = results[metric]["Spearman-what"]
            kendall_what = results[metric]["Kendall-what"]
            spearman_why = results[metric]["Spearman-why"]
            kendall_why = results[metric]["Kendall-why"]

            spearman_what_str = (
                f"\\bfseries {spearman_what:.2f}"
                if is_highest(results, metric, "Spearman-what", textual_metrics)
                else f"{spearman_what:.2f}"
            )
            kendall_what_str = (
                f"\\bfseries {kendall_what:.2f}"
                if is_highest(results, metric, "Kendall-what", textual_metrics)
                else f"{kendall_what:.2f}"
            )
            spearman_why_str = (
                f"\\bfseries {spearman_why:.2f}"
                if is_highest(results, metric, "Spearman-why", textual_metrics)
                else f"{spearman_why:.2f}"
            )
            kendall_why_str = (
                f"\\bfseries {kendall_why:.2f}"
                if is_highest(results, metric, "Kendall-why", textual_metrics)
                else f"{kendall_why:.2f}"
            )

            latex_table += f"{metric} & {spearman_what_str} & {kendall_what_str} & {spearman_why_str} & {kendall_why_str} \\\\\n"

    latex_table += r"\midrule" + "\n"
    latex_table += r"\multicolumn{5}{l}{\textit{Semantic-Similarity Metrics}} \\" + "\n"
    latex_table += r"\midrule" + "\n"

    for metric in semantic_metrics:
        metric_name = "SBERT" if metric == "SentenceBERTScore" else metric
        if metric in results:
            spearman_what = results[metric]["Spearman-what"]
            kendall_what = results[metric]["Kendall-what"]
            spearman_why = results[metric]["Spearman-why"]
            kendall_why = results[metric]["Kendall-why"]

            # Format with bold for highest values (if needed)
            spearman_what_str = (
                f"\\bfseries {spearman_what:.2f}"
                if is_highest(results, metric, "Spearman-what", semantic_metrics)
                else f"{spearman_what:.2f}"
            )
            kendall_what_str = (
                f"\\bfseries {kendall_what:.2f}"
                if is_highest(results, metric, "Kendall-what", semantic_metrics)
                else f"{kendall_what:.2f}"
            )
            spearman_why_str = (
                f"\\bfseries {spearman_why:.2f}"
                if is_highest(results, metric, "Spearman-why", semantic_metrics)
                else f"{spearman_why:.2f}"
            )
            kendall_why_str = (
                f"\\bfseries {kendall_why:.2f}"
                if is_highest(results, metric, "Kendall-why", semantic_metrics)
                else f"{kendall_why:.2f}"
            )

            latex_table += f"{metric_name} & {spearman_what_str} & {kendall_what_str} & {spearman_why_str} & {kendall_why_str} \\\\\n"

    latex_table += r"\midrule" + "\n"
    latex_table += r"\multicolumn{5}{l}{\textit{LLM-based Metrics}} \\" + "\n"
    latex_table += r"\midrule" + "\n"

    if "GPT4-what" in results and "GPT4-why" in results:
        spearman_what = results["GPT4-what"]["Spearman-what"]
        kendall_what = results["GPT4-what"]["Kendall-what"]
        spearman_why = results["GPT4-why"]["Spearman-why"]
        kendall_why = results["GPT4-why"]["Kendall-why"]

        latex_table += f"GPT-4 & \\bfseries {spearman_what:.2f} & \\bfseries {kendall_what:.2f} & \\bfseries {spearman_why:.2f} & \\bfseries {kendall_why:.2f} \\\\\n"

    latex_table += r"\bottomrule" + "\n"
    latex_table += r"\end{tabular}" + "\n"
    latex_table += r"\end{table}"

    with open(output_file, "w") as f:
        f.write(latex_table)


def merge_df_and_analyse_results(llm_metrics_df, auto_metrics_df, select_high_quality_what=False):
    df = pd.read_csv(DATASET_PATH)
    df = pd.merge(df, llm_metrics_df, on="hash", how="outer")
    df = pd.merge(df, auto_metrics_df, on="hash", how="outer")
    df.to_csv("all_metrics_scores.csv", index=False)
    if select_high_quality_what:
        df = df[df["human_what_on_dev"] >= 2.5]

    results = defaultdict(dict)
    for metric in chain(AUTO_METRICS, ["GPT4-what", "GPT4-why"]):
        metric_score = df[metric].to_list()
        human_what_score = df["human_what_on_gen"].to_list()
        human_why_score = df["human_why_on_gen"].to_list()

        results[metric]["Kendall-what"], _ = kendalltau(human_what_score, metric_score)
        results[metric]["Kendall-why"], _ = kendalltau(human_why_score, metric_score)
        results[metric]["Spearman-what"], _ = spearmanr(human_what_score, metric_score)
        results[metric]["Spearman-why"], _ = spearmanr(human_why_score, metric_score)

        plot_scatter(metric, metric_score, human_what_score, human_why_score, "figures")

    if not select_high_quality_what:
        export_to_latex(results, "correlation_comparison.tex")
    else:
        export_to_latex(results, "correlation_comparison_on_high_quality.tex")


if __name__ == "__main__":
    llm_df = get_llm_metrics()
    auto_df = get_auto_metrics()
    merge_df_and_analyse_results(llm_df, auto_df)
    merge_df_and_analyse_results(llm_df, auto_df, True)
