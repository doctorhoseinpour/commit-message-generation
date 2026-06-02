import pandas as pd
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
        print(merged_df)

        merged_df["what_diff_dev_v1"] = abs(merged_df["what_dev"] - merged_df["what_v1"])
        merged_df["what_diff_dev_v2"] = abs(merged_df["what_dev"] - merged_df["what_v2"])
        merged_df["what_diff_v1_v2"] = abs(merged_df["what_v1"] - merged_df["what_v2"])

        merged_df["why_diff_dev_v1"] = abs(merged_df["why_dev"] - merged_df["why_v1"])
        merged_df["why_diff_dev_v2"] = abs(merged_df["why_dev"] - merged_df["why_v2"])
        merged_df["why_diff_v1_v2"] = abs(merged_df["why_v1"] - merged_df["why_v2"])

        what_diff = (
            merged_df["what_diff_dev_v1"].tolist()
            + merged_df["what_diff_dev_v2"].tolist()
            + merged_df["what_diff_v1_v2"].tolist()
        )
        print("what diff:", Counter(what_diff))
        less_than_or_equal_to_half = sum(
            count for diff, count in Counter(what_diff).items() if diff <= 0.5
        )
        less_than_or_equal_to_one = sum(
            count for diff, count in Counter(what_diff).items() if diff <= 1
        )
        between_one_and_two = sum(
            count for diff, count in Counter(what_diff).items() if 1 < diff <= 2
        )
        print(f"Values ≤ 0.5: {less_than_or_equal_to_half}")
        print(f"Values ≤ 1: {less_than_or_equal_to_one}")
        print(f"Values between 1 and 2: {between_one_and_two}")

        why_diff = (
            merged_df["why_diff_dev_v1"].tolist()
            + merged_df["why_diff_dev_v2"].tolist()
            + merged_df["why_diff_v1_v2"].tolist()
        )
        print("why diff:", Counter(why_diff))
        less_than_or_equal_to_half = sum(
            count for diff, count in Counter(why_diff).items() if diff <= 0.5
        )
        less_than_or_equal_to_one = sum(
            count for diff, count in Counter(why_diff).items() if diff <= 1
        )
        between_one_and_two = sum(
            count for diff, count in Counter(why_diff).items() if 1 < diff <= 2
        )
        print(f"Values ≤ 0.5: {less_than_or_equal_to_half}")
        print(f"Values ≤ 1: {less_than_or_equal_to_one}")
        print(f"Values between 1 and 2: {between_one_and_two}")

        results = {}
        for dim in ["what", "why"]:
            cols = [f"{dim}_dev", f"{dim}_v1", f"{dim}_v2"]
            std = merged_df[cols].std(axis=1).mean()
            mad = merged_df.apply(self.mean_absolute_diff, args=(dim,), axis=1).mean()

            results[dim] = {"std": round(std, 2), "mad": round(mad, 2)}

        return results


def generate_latex_table(all_results: Dict) -> str:
    models = list(all_results.keys())

    latex = [
        "\\begin{table}[!h]",
        "\\centering",
        "\\caption{Robustness analysis of different LLMs.}",
        "\\label{tab:robustness}",
        "\\begin{tabular}{p{1.5cm}cccc}",
        "\\toprule",
        "\\multirow{2}{*}{\\textbf{Model}} & \\multicolumn{2}{c}{\\textbf{What Dimension}} & \\multicolumn{2}{c}{\\textbf{Why Dimension}} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "& Std. & MAD & Std. & MAD \\\\",
        "\\midrule",
    ]

    for model in models:
        model_results = all_results[model]
        latex.append(
            f"{model} & {model_results['what']['std']:.2f} & {model_results['what']['mad']:.2f} & "
            f"{model_results['why']['std']:.2f} & {model_results['why']['mad']:.2f} \\\\"
        )

    latex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])

    return "\n".join(latex)


def main():
    models = [
        ("gpt-4-0613", "llm_evaluated/gpt-4-0613"),
        ("Qwen/QwQ-32B", "llm_evaluated/qwq-32b"),
        ("meta-llama/Llama-3.3-70B-Instruct", "llm_evaluated/Llama-3.3-70B-Instruct"),
        ("Qwen/Qwen2.5-72B-Instruct", "llm_evaluated/Qwen2.5-72B-Instruct"),
    ]

    all_results = {}
    for model in models:
        analyzer = CommitAnalyzer(*model)
        all_results[model[0]] = analyzer.analyze()

    latex_table = generate_latex_table(all_results)

    with open("robustness_table.tex", "w") as f:
        f.write(latex_table)


if __name__ == "__main__":
    main()
