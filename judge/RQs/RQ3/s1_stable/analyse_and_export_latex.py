import re
import os
import pandas as pd
from collections import Counter

MODELS = [
    "gpt-4-0613",
    "Qwen/QwQ-32B",
    "meta-llama/Llama-3.3-70B-Instruct",
    "Qwen/Qwen2.5-72B-Instruct",
]


def mean_absolute_what_diff(row):
    return (
        abs(row["what_v1"] - row["what_v2"])
        + abs(row["what_v2"] - row["what_v3"])
        + abs(row["what_v1"] - row["what_v3"])
    ) / 3


def mean_absolute_why_diff(row):
    return (
        abs(row["why_v1"] - row["why_v2"])
        + abs(row["why_v2"] - row["why_v3"])
        + abs(row["why_v1"] - row["why_v3"])
    ) / 3


def list_runtime_results(model):
    files = os.listdir(model)
    settings = set(file[:-3] for file in files)
    files = [os.path.join(model, file) for file in settings]
    return files


def analys_runtime_reuslt(file_name: str, model_prefix):
    v1 = os.path.join(file_name + "_v1", "evaluated_commit_messages.csv")
    v2 = os.path.join(file_name + "_v2", "evaluated_commit_messages.csv")
    v3 = os.path.join(file_name + "_v3", "evaluated_commit_messages.csv")
    df_v1 = pd.read_csv(v1)
    df_v2 = pd.read_csv(v2)
    df_v3 = pd.read_csv(v3)
    df_v1 = df_v1[["hash", f"{model_prefix}_What", f"{model_prefix}_Why"]]
    df_v2 = df_v2[["hash", f"{model_prefix}_What", f"{model_prefix}_Why"]]
    df_v3 = df_v3[["hash", f"{model_prefix}_What", f"{model_prefix}_Why"]]
    df_v1.rename(
        columns={
            f"{model_prefix}_What": f"what_v1",
            f"{model_prefix}_Why": f"why_v1",
        },
        inplace=True,
    )
    df_v2.rename(
        columns={
            f"{model_prefix}_What": f"what_v2",
            f"{model_prefix}_Why": f"why_v2",
        },
        inplace=True,
    )
    df_v3.rename(
        columns={
            f"{model_prefix}_What": f"what_v3",
            f"{model_prefix}_Why": f"why_v3",
        },
        inplace=True,
    )
    merged = pd.merge(df_v1, df_v2, on="hash")
    merged = pd.merge(merged, df_v3, on="hash")

    merged["what_std"] = merged[["what_v1", "what_v2", "what_v3"]].std(axis=1)
    merged["why_std"] = merged[["why_v1", "why_v2", "why_v3"]].std(axis=1)

    average_what_std = merged["what_std"].mean()
    average_why_std = merged["why_std"].mean()

    merged["what_absolute_diff"] = merged.apply(mean_absolute_what_diff, axis=1)
    average_what_absd = merged["what_absolute_diff"].mean()

    merged["why_absolute_diff"] = merged.apply(mean_absolute_why_diff, axis=1)
    average_why_absd = merged["why_absolute_diff"].mean()

    merged["what_diff_v1_v2"] = abs(merged["what_v1"] - merged["what_v2"])
    merged["what_diff_v2_v3"] = abs(merged["what_v2"] - merged["what_v3"])
    merged["what_diff_v1_v3"] = abs(merged["what_v1"] - merged["what_v3"])

    merged["why_diff_v1_v2"] = abs(merged["why_v1"] - merged["why_v2"])
    merged["why_diff_v2_v3"] = abs(merged["why_v2"] - merged["why_v3"])
    merged["why_diff_v1_v3"] = abs(merged["why_v1"] - merged["why_v3"])

    what_diff = (
        merged["what_diff_v1_v2"].tolist()
        + merged["what_diff_v2_v3"].tolist()
        + merged["what_diff_v1_v3"].tolist()
    )

    why_diff = (
        merged["why_diff_v1_v2"].tolist()
        + merged["why_diff_v2_v3"].tolist()
        + merged["why_diff_v1_v3"].tolist()
    )

    what_diff_counter = Counter(what_diff)
    why_diff_counter = Counter(why_diff)
    res = {
        "what_avg_std": f"{average_what_std:.4f}",
        "why_avg_std": f"{average_why_std:.4f}",
        "what_avg_absd": f"{average_what_absd:.4f}",
        "why_avg_absd": f"{average_why_absd:.4f}",
        "what_diff_0": what_diff_counter[0],
        "what_diff_1": what_diff_counter[1],
        "what_diff_2": what_diff_counter[2],
        "what_diff_3": what_diff_counter[3],
        "what_diff_4": what_diff_counter[4],
        "why_diff_0": why_diff_counter[0],
        "why_diff_1": why_diff_counter[1],
        "why_diff_2": why_diff_counter[2],
        "why_diff_3": why_diff_counter[3],
        "why_diff_4": why_diff_counter[4],
    }
    return res


def generate_latex_table(results_dict):
    latex = """\\begin{table}[t]
\\caption{Reproducibility analysis of different LLMs across temperature settings.}
\\small
\\label{tab:reproducibility}
\\centering
\\small
\\begin{tabular}{llllccccc}
\\toprule
\\multirow{2}{*}{Model} & \\multirow{2}{*}{Dim} & \\multirow{2}{*}{Metric} & \\multicolumn{5}{c}{Temperature} \\\\
\\cmidrule(lr){4-8}
& & & 0.00 & 0.25 & 0.50 & 0.75 & 1.00 \\\\\n\\midrule\n"""

    for model_name, temp_data in results_dict.items():
        display_name = model_name.split("/")[-1] if "/" in model_name else model_name

        temperatures = sorted(temp_data.keys())

        latex += f"\\multirow{{4}}{{*}}{{{display_name}}} & \\multirow{{2}}{{*}}{{What}} & Std. "
        for temp in temperatures:
            latex += f"& {float(temp_data[temp]['what_avg_std']):.2f} "
        latex += "\\\\\n"

        latex += "& & MAD "
        for temp in temperatures:
            latex += f"& {float(temp_data[temp]['what_avg_absd']):.2f} "
        latex += "\\\\\n"

        latex += "\\cmidrule(lr){2-8}\n"

        latex += f"& \\multirow{{2}}{{*}}{{Why}} & Std. "
        for temp in temperatures:
            latex += f"& {float(temp_data[temp]['why_avg_std']):.2f} "
        latex += "\\\\\n"

        latex += "& & MAD "
        for temp in temperatures:
            latex += f"& {float(temp_data[temp]['why_avg_absd']):.2f} "
        latex += "\\\\\n"

        if model_name != list(results_dict.keys())[-1]:
            latex += "\\midrule\n"

    latex += """\\bottomrule
\\end{tabular}
\\end{table}"""

    return latex


def extract_version(name: str):
    pattern = r"_t(\d+(?:\.\d+)?)"
    match = re.search(pattern, name)
    if match:
        temperature = match.group(1)
        return float(temperature)
    else:
        raise ValueError(f"No temperature found in the string: {name}")


if __name__ == "__main__":
    res = {}
    for model in MODELS:
        model_res = {}
        files = list_runtime_results(model)
        for file in files:
            tmp = extract_version(file)
            model_res[tmp] = analys_runtime_reuslt(file, model)
        res[model] = model_res
        print(model, model_res)

    with open("result.tex", "w") as f:
        f.write(generate_latex_table(res))
