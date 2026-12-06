import argparse
import os
from pathlib import Path

from . import annotation, dataset, evaluate, lexicon, stream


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
    fetch.set_defaults(run=lambda args: print(dataset.download(args.archive)))

    evaluate_cmd = commands.add_parser("evaluate", help="benchmark selected models and export errors")
    evaluate_cmd.add_argument("--archive", type=Path, default=dataset.ARCHIVE)
    evaluate_cmd.add_argument("--out", type=Path, default=Path("artifacts/evaluation"))
    evaluate_cmd.add_argument("--test-per-label", type=positive, default=100)
    evaluate_cmd.add_argument("--train-per-label", type=positive, help="optional training cap per class")
    evaluate_cmd.add_argument("--batch-size", type=positive, default=16)
    evaluate_cmd.add_argument("--models", nargs="+", choices=("lexicon", "spark", "transformer"),
                              default=["lexicon", "spark", "transformer"])
    evaluate_cmd.set_defaults(run=evaluate.evaluate)

    sample = commands.add_parser("annotation-sample", help="export identical blind annotation sheets")
    sample.add_argument("--archive", type=Path, default=dataset.ARCHIVE)
    sample.add_argument("--out", type=Path, default=Path("artifacts/annotation"))
    sample.add_argument("--per-label", type=positive, default=15)
    sample.add_argument("--include-challenge", action="store_true")
    sample.set_defaults(run=lambda args: print(
        f"Exported {annotation.export(args.archive, args.out, args.per_label, args.include_challenge)} items per sheet"
    ))

    agreement = commands.add_parser("agreement", help="compute agreement for two completed sheets")
    agreement.add_argument("first", type=Path)
    agreement.add_argument("second", type=Path)
    agreement.add_argument("--out", type=Path)
    agreement.add_argument("--reference-archive", type=Path, help="also compare each reader with UCI source labels")
    agreement.set_defaults(run=lambda args: annotation.write_agreement(
        args.first, args.second, args.out, args.reference_archive,
    ))

    predict = commands.add_parser("predict", help="classify a single text locally")
    predict.add_argument("text")
    predict.set_defaults(run=lambda args: print(lexicon.predict(args.text)))

    serve = commands.add_parser("serve", help="open the local demonstration dashboard")
    serve.add_argument("--port", type=positive, default=8000)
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
    worker.add_argument("--model", choices=("lexicon", "transformer"), default="lexicon")
    worker.set_defaults(run=stream.consume)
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
