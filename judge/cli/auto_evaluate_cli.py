import json
from pathlib import Path
from argparse import ArgumentParser

import pandas as pd

from cmeval.auto_metrics import get_metric


AUTO_METRICS = [
    "BLEU",
    "METEOR",
    "ROUGE-L",
    "CIDEr",
    "BERTScore",
    "SentenceBERTScore",
]

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--ref", type=str)
    parser.add_argument("--gen", type=str)
    parser.add_argument("--save_path", type=str)
    parser.add_argument("--export_details", action="store_true")
    args = parser.parse_args()
    print(args)
    df = pd.read_csv(args.data_path)
    references = df[args.ref].to_list()
    predictions = df[args.gen].to_list()
    auto_metrics = [(name, get_metric(name)) for name in AUTO_METRICS]
    for name, metric in auto_metrics:
        df[name] = metric.compute_per_example(references=references, predictions=predictions)
        if name == "METEOR" and args.export_details:
            _, details = metric.compute_per_example(
                references=references, predictions=predictions, return_details=True
            )
            json_details = [json.dumps(item, indent=4) for item in details]
            df[f"{name}_details"] = json_details
    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.save_path, index=False)
