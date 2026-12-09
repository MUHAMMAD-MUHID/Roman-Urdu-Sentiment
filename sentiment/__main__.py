import argparse
import os
from pathlib import Path

from . import annotation, daraz, dataset, evaluate, lexicon, scoring, silver, stream
from . import export as training_export


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description="Roman Urdu and English sentiment analysis")
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("download", help="download the UCI dataset")
    fetch.add_argument("--archive", type=Path, default=dataset.ARCHIVE)
    fetch.add_argument("--silver", action="store_true", help="also fetch the silver corpus")

    def fetch_all(args):
        print(dataset.download(args.archive))
        if args.silver:
            print(silver.download())

    fetch.set_defaults(run=fetch_all)

    evaluate_cmd = commands.add_parser("evaluate", help="benchmark selected models and export errors")
    evaluate_cmd.add_argument("--archive", type=Path, default=dataset.ARCHIVE)
    evaluate_cmd.add_argument("--out", type=Path, default=Path("artifacts/evaluation"))
    evaluate_cmd.add_argument("--test-per-label", type=positive, default=100)
    evaluate_cmd.add_argument("--train-per-label", type=positive, help="optional training cap per class")
    evaluate_cmd.add_argument("--batch-size", type=positive, default=16)
    evaluate_cmd.add_argument("--silver", type=Path, nargs="?", const=silver.PATH,
                              help="also use the silver corpus (default data/raw/inferencelab.csv)")
    evaluate_cmd.add_argument("--silver-test-per-label", type=positive, default=500)
    evaluate_cmd.add_argument("--save-models", type=Path, help="folder for the fitted Spark pipelines")
    evaluate_cmd.add_argument("--reuse", type=Path,
                              help="take Spark and XLM-R predictions from an earlier predictions.csv instead of rerunning")
    evaluate_cmd.add_argument("--gpu-results", type=Path,
                              help="folder with results.json from the Kaggle GPU run, copied into the report")
    evaluate_cmd.add_argument("--models", nargs="+", choices=("lexicon", "spark", "transformer", "finetuned"),
                              default=["lexicon", "spark", "transformer"])
    evaluate_cmd.set_defaults(run=evaluate.evaluate)

    export_cmd = commands.add_parser("export-training-data", help="write the train/test splits as CSV for GPU training")
    export_cmd.add_argument("--archive", type=Path, default=dataset.ARCHIVE)
    export_cmd.add_argument("--silver", type=Path, default=silver.PATH)
    export_cmd.add_argument("--daraz", type=Path, default=daraz.PATH)
    export_cmd.add_argument("--daraz-test-per-label", type=positive, default=100)
    export_cmd.add_argument("--out", type=Path, default=Path("artifacts/gpu/data"))
    export_cmd.add_argument("--test-per-label", type=positive, default=100)
    export_cmd.add_argument("--silver-test-per-label", type=positive, default=500)
    export_cmd.set_defaults(run=training_export.export_training_data)

    sample = commands.add_parser("annotation-sample", help="export identical blind annotation sheets")
    sample.add_argument("--archive", type=Path, default=dataset.ARCHIVE)
    sample.add_argument("--out", type=Path, default=Path("artifacts/annotation"))
    sample.add_argument("--per-label", type=positive, default=15)
    sample.add_argument("--include-challenge", action="store_true")
    sample.set_defaults(run=lambda args: print(
        f"Exported {annotation.export(args.archive, args.out, args.per_label, args.include_challenge)} items per sheet"
    ))

    agreement = commands.add_parser("agreement", help="compute agreement for two completed sheets")
    completed = Path("artifacts/annotation/completed")
    agreement.add_argument("first", type=Path, nargs="?", default=completed / "annotator-a.csv")
    agreement.add_argument("second", type=Path, nargs="?", default=completed / "annotator-b.csv")
    agreement.add_argument("--out", type=Path, default=Path("artifacts/annotation/agreement.json"))
    agreement.add_argument("--reference-archive", type=Path, default=dataset.ARCHIVE,
                           help="also compare each reader with UCI source labels")
    agreement.add_argument("--annotators", choices=("human", "ai"), default="human",
                           help="who produced the labels; shown beside the result")
    agreement.set_defaults(run=lambda args: annotation.write_agreement(
        args.first, args.second, args.out, args.reference_archive, args.annotators,
    ))

    label = commands.add_parser("annotate", help="open the blind labeling page for one annotator")
    label.add_argument("annotator", choices=("a", "b"))
    label.add_argument("--sheets", type=Path, default=Path("artifacts/annotation/round-1"))
    label.add_argument("--completed", type=Path, default=Path("artifacts/annotation/completed"))
    label.add_argument("--host", default="127.0.0.1")
    label.add_argument("--port", type=positive, default=8001)

    def annotate_run(args):
        from . import annotate
        annotate.run(args)

    label.set_defaults(run=annotate_run)

    stats_cmd = commands.add_parser("stats", help="confidence intervals and significance tests for the benchmark")
    stats_cmd.add_argument("--evaluation", type=Path, default=Path("artifacts/evaluation"))
    stats_cmd.add_argument("--resamples", type=positive, default=2000)

    def stats_run(args):
        from . import stats
        stats.write(args)

    stats_cmd.set_defaults(run=stats_run)

    export = commands.add_parser("export-model", help="write model.npz for a saved Spark pipeline")
    export.add_argument("directory", type=Path)

    def export_run(args):
        from .modeling import export_spark_model
        print(export_spark_model(args.directory))

    export.set_defaults(run=export_run)

    predict = commands.add_parser("predict", help="classify a single text locally")
    predict.add_argument("text")
    predict.set_defaults(run=lambda args: print(lexicon.predict(args.text)))

    serve = commands.add_parser("serve", help="open the local demonstration dashboard")
    serve.add_argument("--port", type=positive, default=8000)
    serve.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 inside a container")
    serve.add_argument("--broker", default=os.environ.get("KAFKA_BROKER", "localhost:9092"))
    from .dashboard import run_dashboard
    serve.set_defaults(run=run_dashboard)

    kafka = commands.add_parser("kafka", help="publish and process a live stream")
    kafka.add_argument("--broker", default=os.environ.get("KAFKA_BROKER", "localhost:9092"))
    kafka_commands = kafka.add_subparsers(required=True)
    topics = kafka_commands.add_parser("init")
    topics.set_defaults(run=stream.init_topics)
    publish = kafka_commands.add_parser("publish")
    publish.add_argument("text", nargs="?", help="omit to read one event per stdin line")
    publish.set_defaults(run=stream.publish)
    worker = kafka_commands.add_parser("worker")
    worker.add_argument("--group", default="roman-urdu-worker-v1")
    worker.add_argument("--limit", type=positive)
    worker.add_argument("--model", choices=scoring.METHODS, default="lexicon")
    worker.set_defaults(run=stream.consume)
    load = kafka_commands.add_parser("load", help="replay corpus text into Kafka at full speed")
    load.add_argument("--count", type=positive, default=10000)
    load.set_defaults(run=stream.load_test)
    streaming_cmd = kafka_commands.add_parser("stream", help="Spark Structured Streaming job writing the lake")
    streaming_cmd.add_argument("--lake", type=Path)
    streaming_cmd.add_argument("--methods", nargs="+", choices=scoring.METHODS, default=list(scoring.METHODS))
    streaming_cmd.add_argument("--primary", choices=scoring.METHODS, default="transformer")
    streaming_cmd.add_argument("--interval", type=positive, default=2, help="seconds between micro-batches")
    streaming_cmd.add_argument("--max-per-batch", type=positive, default=5000)
    streaming_cmd.add_argument("--run-seconds", type=positive, help="stop after this long (for tests)")

    def run_streaming(args):
        from . import streaming
        args.lake = args.lake or streaming.LAKE
        streaming.run(args)

    streaming_cmd.set_defaults(run=run_streaming)
    watch = kafka_commands.add_parser("watch")
    watch.add_argument("--group")
    watch.add_argument("--limit", type=positive)
    watch.set_defaults(run=lambda args: stream.consume(args, show=True))

    args = parser.parse_args()
    try:
        args.run(args)
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()
