import pandas


def select_cases(df, model_metric, human_metric, threshold):
    model_scores = sorted(list(set(df[model_metric])))
    human_scores = sorted(list(set(df[human_metric])))

    model_threshold = model_scores[int(len(model_scores) * threshold)]
    human_threshold = human_scores[int(len(human_scores) * (1 - threshold))]
    case1 = df[(df[model_metric] < model_threshold) & (df[human_metric] > human_threshold)]

    model_threshold = model_scores[int(len(model_scores) * (1 - threshold))]
    human_threshold = human_scores[int(len(human_scores) * threshold)]
    case2 = df[(df[model_metric] > model_threshold) & (df[human_metric] < human_threshold)]

    merge = pandas.concat([case1, case2])
    merge.to_csv(f"{model_metric}.csv", index=False)
    print(merge)


if __name__ == "__main__":
    df = pandas.read_csv("../all_metrics_scores.csv")
    select_cases(df, "METEOR", "human_what_on_gen", 0.3)
    # select_cases(df, "GPT4-what", "human_what_on_gen", 0.3)
