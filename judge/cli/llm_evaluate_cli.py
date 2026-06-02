from cmeval.pipelines import CommitMessageEvaluatePipeline
from cmeval.config import EvalConfig

if __name__ == "__main__":
    config = EvalConfig.from_cli()
    pipeline = CommitMessageEvaluatePipeline(config)
    dataset = pipeline.run(save_df=True)
    # pipeline.show_correlation(dataset)
