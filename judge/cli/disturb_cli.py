from cmeval.pipelines import CommitMessageDisturbPipeline
from cmeval.config import BaseConfig

if __name__ == "__main__":
    config = BaseConfig.from_cli()
    pipeline = CommitMessageDisturbPipeline(config)
    dataset = pipeline.run(save_df=True)
