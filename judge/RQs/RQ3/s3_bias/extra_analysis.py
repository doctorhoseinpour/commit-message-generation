import pandas as pd


def get_average_df(df1, df2, df3):
    merged_df = df1.merge(df2, on="hash", suffixes=("_1", "_2"))
    merged_df = merged_df.merge(df3, on="hash")

    what_cols = ["gpt-4-0613_What_1", "gpt-4-0613_What_2", "gpt-4-0613_What"]
    merged_df["gpt-4-0613_What_avg"] = merged_df[what_cols].mean(axis=1)

    why_cols = ["gpt-4-0613_Why_1", "gpt-4-0613_Why_2", "gpt-4-0613_Why"]
    merged_df["gpt-4-0613_Why_avg"] = merged_df[why_cols].mean(axis=1)

    result_df = merged_df[["hash", "gpt-4-0613_What_avg", "gpt-4-0613_Why_avg"]]
    return result_df


if __name__ == "__main__":
    dataset = pd.read_csv("/opt/tiger/cmg_eval/datasets/commits.csv")

    human_same_what_score_sha = set(
        dataset[dataset["human_what_on_dev"] == dataset["human_what_on_gen"]]["hash"]
    )
    human_same_why_score_sha = set(
        dataset[dataset["human_why_on_dev"] == dataset["human_why_on_gen"]]["hash"]
    )
    print(len(human_same_what_score_sha), len(human_same_why_score_sha))

    llm_on_human_1 = pd.read_csv(
        "/opt/tiger/cmg_eval/RQs/RQ1/gpt-4-0613/unified_few-shot-cot_git_diff_u3_v1/evaluated_commit_messages.csv"
    )
    llm_on_human_2 = pd.read_csv(
        "/opt/tiger/cmg_eval/RQs/RQ1/gpt-4-0613/unified_few-shot-cot_git_diff_u3_v2/evaluated_commit_messages.csv"
    )
    llm_on_human_3 = pd.read_csv(
        "/opt/tiger/cmg_eval/RQs/RQ1/gpt-4-0613/unified_few-shot-cot_git_diff_u3_v3/evaluated_commit_messages.csv"
    )
    llm_on_human_1 = llm_on_human_1[["hash", "gpt-4-0613_What", "gpt-4-0613_Why"]]
    llm_on_human_2 = llm_on_human_2[["hash", "gpt-4-0613_What", "gpt-4-0613_Why"]]
    llm_on_human_3 = llm_on_human_3[["hash", "gpt-4-0613_What", "gpt-4-0613_Why"]]

    llm_on_human = get_average_df(llm_on_human_1, llm_on_human_2, llm_on_human_3)

    llm_on_llm_1 = pd.read_csv(
        "/opt/tiger/cmg_eval/RQs/RQ2/llm_evaluated/v1/evaluated_commit_messages.csv"
    )
    llm_on_llm_2 = pd.read_csv(
        "/opt/tiger/cmg_eval/RQs/RQ2/llm_evaluated/v2/evaluated_commit_messages.csv"
    )
    llm_on_llm_3 = pd.read_csv(
        "/opt/tiger/cmg_eval/RQs/RQ2/llm_evaluated/v3/evaluated_commit_messages.csv"
    )
    llm_on_llm_1 = llm_on_llm_1[["hash", "gpt-4-0613_What", "gpt-4-0613_Why"]]
    llm_on_llm_2 = llm_on_llm_2[["hash", "gpt-4-0613_What", "gpt-4-0613_Why"]]
    llm_on_llm_3 = llm_on_llm_3[["hash", "gpt-4-0613_What", "gpt-4-0613_Why"]]

    llm_on_llm = get_average_df(llm_on_llm_1, llm_on_llm_2, llm_on_llm_3)

    what_sub_human = llm_on_human[llm_on_human["hash"].isin(human_same_what_score_sha)]
    what_sub_llm = llm_on_llm[llm_on_llm["hash"].isin(human_same_what_score_sha)]
    print(what_sub_human["gpt-4-0613_What_avg"].mean())
    print(what_sub_llm["gpt-4-0613_What_avg"].mean())

    print("============")

    why_sub_human = llm_on_human[llm_on_human["hash"].isin(human_same_why_score_sha)]
    why_sub_llm = llm_on_llm[llm_on_llm["hash"].isin(human_same_why_score_sha)]
    print(why_sub_human["gpt-4-0613_Why_avg"].mean())
    print(why_sub_llm["gpt-4-0613_Why_avg"].mean())
