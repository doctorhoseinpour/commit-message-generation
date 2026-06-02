from datasets import Dataset, DatasetDict, load_dataset, load_from_disk


class DatasetReader:
    @staticmethod
    def read_from_path(data_path) -> Dataset:
        if data_path.endswith(".json") or data_path.endswith(".jsonl"):
            dataset = load_dataset("json", data_files=data_path)
        elif data_path.endswith(".parquet"):
            dataset = load_dataset("parquet", data_files=data_path)
        elif data_path.endswith(".csv"):
            dataset = load_dataset("csv", data_files=data_path)
        else:
            dataset = load_from_disk(data_path)

        if isinstance(dataset, DatasetDict):
            print(
                f"WARNING: the dataset is a DatasetDict, we will concatenate it into a single dataset, keys includes: {dataset.keys()}"
            )
            combined_dataset = None
            for split in dataset.keys():
                if combined_dataset is None:
                    combined_dataset = dataset[split]
                else:
                    combined_dataset = combined_dataset.concatenate(dataset[split])
            dataset = combined_dataset

        return dataset
