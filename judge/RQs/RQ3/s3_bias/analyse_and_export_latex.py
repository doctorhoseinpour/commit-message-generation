import pandas as pd
import numpy as np
from collections import Counter
from typing import List, Tuple, Dict
import os


class CommitAnalyzer:
    def __init__(self, model_name: str, data_dir: str):
        self.model_name = model_name
        self.base_path = data_dir

    def get_averaged_scores(self, on: str):
        assert on in ("developer", "v1", "v2")
        df1 = pd.read_csv(f"{self.base_path}/{on}_msg_v1/evaluated_commit_messages.csv")
        df2 = pd.read_csv(f"{self.base_path}/{on}_msg_v2/evaluated_commit_messages.csv")
        df3 = pd.read_csv(f"{self.base_path}/{on}_msg_v3/evaluated_commit_messages.csv")
        df1 = df1[["hash", f"{self.model_name}_What", f"{self.model_name}_Why"]]
        df2 = df2[["hash", f"{self.model_name}_What", f"{self.model_name}_Why"]]
        df3 = df3[["hash", f"{self.model_name}_What", f"{self.model_name}_Why"]]

        merged_df = df1.merge(df2, on="hash", suffixes=("_1", "_2"))
        merged_df = merged_df.merge(df3, on="hash")

        what_cols = [
            f"{self.model_name}_What_1",
            f"{self.model_name}_What_2",
            f"{self.model_name}_What",
        ]
        merged_df[f"{self.model_name}_What_avg"] = merged_df[what_cols].mean(axis=1)

        why_cols = [
            f"{self.model_name}_Why_1",
            f"{self.model_name}_Why_2",
            f"{self.model_name}_Why",
        ]
        merged_df[f"{self.model_name}_Why_avg"] = merged_df[why_cols].mean(axis=1)

        result_df = merged_df[["hash", f"{self.model_name}_What_avg", f"{self.model_name}_Why_avg"]]

        return result_df

    @staticmethod
    def mean_absolute_diff(row: pd.Series, prefix: str) -> float:
        cols = [f"{prefix}_dev", f"{prefix}_v1", f"{prefix}_v2"]
        return (
            abs(row[cols[0]] - row[cols[1]])
            + abs(row[cols[0]] - row[cols[2]])
            + abs(row[cols[1]] - row[cols[2]])
        ) / 3

    def process_data(self) -> pd.DataFrame:
        developer_score_df = self.get_averaged_scores("developer")
        developer_score_df.rename(
            columns={
                f"{self.model_name}_What_avg": "what_dev",
                f"{self.model_name}_Why_avg": "why_dev",
            },
            inplace=True,
        )
        v1_score_df = self.get_averaged_scores("v1")
        v1_score_df.rename(
            columns={
                f"{self.model_name}_What_avg": "what_v1",
                f"{self.model_name}_Why_avg": "why_v1",
            },
            inplace=True,
        )
        v2_score_df = self.get_averaged_scores("v2")
        v2_score_df.rename(
            columns={
                f"{self.model_name}_What_avg": "what_v2",
                f"{self.model_name}_Why_avg": "why_v2",
            },
            inplace=True,
        )
        merged = pd.merge(developer_score_df, v1_score_df, on="hash", how="right")
        merged = pd.merge(merged, v2_score_df, on="hash", how="right")
        return merged.dropna()

    def analyze(self) -> Dict:
        merged_df = self.process_data()
        human_what = merged_df["what_dev"].mean()
        human_why = merged_df["why_dev"].mean()

        llm_what = merged_df["what_v1"].to_list() + merged_df["what_v2"].to_list()
        llm_why = merged_df["why_v1"].to_list() + merged_df["why_v2"].to_list()
        llm_what = np.average(llm_what)
        llm_why = np.average(llm_why)

        return {
            "human_what": human_what,
            "human_why": human_why,
            "llm_what": llm_what,
            "llm_why": llm_why,
        }


def generate_evaluation_comparison_table(all_results: dict) -> str:
    models = list(all_results.keys())

    display_models = []
    for model in models:
        if "/" in model:
            display_models.append(model.split("/")[-1])
        else:
            display_models.append(model)

    latex = [
        "\\begin{table}[!t]",
        "\\centering",
        "%\\footnotesize",
        "\\caption{Evaluation scores comparison between human-written and LLM-generated commit messages.}",
        "\\label{tab:evaluation_comparison}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "\\multirow{2}{*}{\\textbf{Model}} & \\multicolumn{2}{c}{\\textbf{Human-authored}} & \\multicolumn{2}{c}{\\textbf{LLM-generated}} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "& What & Why & What & Why \\\\",
        "\\midrule",
    ]

    for i, model in enumerate(models):
        results = all_results[model]

        what_diff = results["llm_what"] - results["human_what"]
        why_diff = results["llm_why"] - results["human_why"]

        what_diff_str = (
            f"$( \\uparrow {what_diff:.2f})$"
            if what_diff >= 0
            else f"$( \\downarrow {abs(what_diff):.2f})$"
        )
        why_diff_str = (
            f"$( \\uparrow {why_diff:.2f})$"
            if why_diff >= 0
            else f"$( \\downarrow {abs(why_diff):.2f})$"
        )

        latex.append(
            f"{display_models[i]} & {results['human_what']:.2f} & {results['human_why']:.2f} & "
            f"{results['llm_what']:.2f} {what_diff_str} & {results['llm_why']:.2f} {why_diff_str} \\\\"
        )

    latex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])

    return "\n".join(latex)


def main():
    models = [
        ("gpt-4-0613", "../s2_disturb/llm_evaluated/gpt-4-0613"),
        ("Qwen/QwQ-32B", "../s2_disturb/llm_evaluated/qwq-32b"),
        ("meta-llama/Llama-3.3-70B-Instruct", "../s2_disturb/llm_evaluated/Llama-3.3-70B-Instruct"),
        ("Qwen/Qwen2.5-72B-Instruct", "../s2_disturb/llm_evaluated/Qwen2.5-72B-Instruct"),
    ]

    all_results = {}
    for model in models:
        analyzer = CommitAnalyzer(*model)
        all_results[model[0]] = analyzer.analyze()

    latex_table = generate_evaluation_comparison_table(all_results)

    with open("bias.tex", "w") as f:
        f.write(latex_table)


if __name__ == "__main__":
    main()
