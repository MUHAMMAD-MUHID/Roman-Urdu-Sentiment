"""Spark Structured Streaming job: Kafka -> validate -> score -> Parquet lake + Kafka predictions.

Layout of the lake (default artifacts/lake):
  events/   one row per valid event, with the prediction from every available method
  metrics/  per-minute counts by method and label
  invalid/  messages that failed validation (also sent to the dead-letter topic)
  checkpoints/  Spark's record of consumed Kafka offsets
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from . import scoring, stream
from .dataset import ROOT
from .text import normalize

LAKE = ROOT / "artifacts/lake"
KAFKA_PACKAGE = "org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.1"
EVENT_SCHEMA = ("id string, text string, normalized string, received_at timestamp, kafka_partition int, "
                "kafka_offset long, lexicon string, spark string, transformer string, finetuned string, sentiment string")
METRIC_SCHEMA = "minute timestamp, method string, label string, events long"
INVALID_SCHEMA = "source string, error string, received_at timestamp"


def split_batch(rows, methods, primary):
    """Turn raw Kafka rows into scored events, invalid records and per-minute counts."""
    valid, invalid = [], []
    for row in rows:
        try:
            event = stream.parse_event(row["value"])
        except (ValueError, TypeError) as error:
            invalid.append({"source": f"{row['topic']}:{row['partition']}:{row['offset']}",
                            "error": str(error), "received_at": row["timestamp"]})
            continue
        valid.append({**event, "partition": row["partition"], "offset": row["offset"],
                      "received_at": row["timestamp"]})
    scored = scoring.classify_all([event["text"] for event in valid], methods) if valid else {}
    events, counts = [], {}
    for index, event in enumerate(valid):
        labels = {method: scored[method][index] for method in methods}
        events.append({
            "id": event["id"], "text": event["text"], "normalized": " ".join(normalize(event["text"])),
            "received_at": event["received_at"], "kafka_partition": event["partition"], "kafka_offset": event["offset"],
            **{method: labels.get(method) for method in scoring.METHODS}, "sentiment": labels[primary],
        })
        minute = event["received_at"].replace(second=0, microsecond=0)
        for method, label in labels.items():
            counts[(minute, method, label)] = counts.get((minute, method, label), 0) + 1
    metrics = [{"minute": minute, "method": method, "label": label, "events": total}
               for (minute, method, label), total in counts.items()]
    return events, invalid, metrics


class Summary:
    """Running totals the dashboard reads from lake/summary.json (small, written atomically)."""

    def __init__(self, path):
        self.path = Path(path)
        self.data = {"events": 0, "invalid": 0, "batches": 0, "by_method": {}, "per_minute": {},
                     "last_batch": None, "started_at": datetime.now(timezone.utc).isoformat()}
        if self.path.is_file():
            self.data = {**self.data, **json.loads(self.path.read_text(encoding="utf-8"))}

    def update(self, events, invalid, metrics, seconds, now):
        data = self.data
        data["events"] += len(events)
        data["invalid"] += len(invalid)
        data["batches"] += 1
        for item in metrics:
            labels = data["by_method"].setdefault(item["method"], {})
            labels[item["label"]] = labels.get(item["label"], 0) + item["events"]
        for event in events:
            key = event["received_at"].replace(second=0, microsecond=0).isoformat()
            data["per_minute"][key] = data["per_minute"].get(key, 0) + 1
        data["per_minute"] = dict(sorted(data["per_minute"].items())[-120:])
        delays = [(now - event["received_at"]).total_seconds() * 1000 for event in events]
        data["last_batch"] = {
            "events": len(events), "invalid": len(invalid), "seconds": round(seconds, 3),
            "events_per_second": round(len(events) / seconds, 1) if seconds > 0 else None,
            "mean_latency_ms": round(sum(delays) / len(delays)) if delays else None,
            "finished_at": now.isoformat(),
        }
        data["updated_at"] = now.isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
        temporary.replace(self.path)


def run(args):
    from pyspark.sql import SparkSession

    lake = Path(args.lake)
    methods = [method for method in args.methods if method in scoring.available()]
    if not methods:
        raise SystemExit("None of the requested methods can run here")
    primary = args.primary if args.primary in methods else methods[0]
    spark = (SparkSession.builder.master("local[2]").appName("RomanUrduStreaming")
             .config("spark.jars.packages", KAFKA_PACKAGE).config("spark.ui.enabled", "false")
             .config("spark.sql.shuffle.partitions", "2").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    producer = stream.producer(args.broker)
    summary = Summary(lake / "summary.json")

    def handle(batch, batch_id):
        rows = [{"value": row.value, "topic": row.topic, "partition": row.partition, "offset": row.offset,
                 "timestamp": row.timestamp.replace(tzinfo=timezone.utc) if row.timestamp.tzinfo is None else row.timestamp}
                for row in batch.collect()]
        if not rows:
            return
        started = monotonic()
        events, invalid, metrics = split_batch(rows, methods, primary)
        stream.send_many(producer, stream.OUTPUT, [(event["id"], {
            "id": event["id"], "text": event["text"], "sentiment": event["sentiment"],
            "model": stream.MODEL_NAMES[primary],
            "predictions": {method: event[method] for method in methods}}) for event in events])
        stream.send_many(producer, stream.DEAD, [(record["source"], {"source": record["source"], "error": record["error"]})
                                                 for record in invalid])
        for name, data, schema in (("events", events, EVENT_SCHEMA), ("invalid", invalid, INVALID_SCHEMA),
                                   ("metrics", metrics, METRIC_SCHEMA)):
            if data:
                spark.createDataFrame(data, schema).write.mode("append").parquet((lake / name).resolve().as_uri())
        summary.update(events, invalid, metrics, monotonic() - started, datetime.now(timezone.utc))
        print(f"{datetime.now(timezone.utc):%H:%M:%S} batch {batch_id}: {len(events)} scored, "
              f"{len(invalid)} invalid", flush=True)

    raw = (spark.readStream.format("kafka").option("kafka.bootstrap.servers", args.broker)
           .option("subscribe", stream.INPUT).option("startingOffsets", "earliest")
           .option("failOnDataLoss", "false").option("maxOffsetsPerTrigger", args.max_per_batch).load())
    decoded = raw.selectExpr("CAST(value AS STRING) AS value", "topic", "partition", "offset", "timestamp")
    query = (decoded.writeStream.foreachBatch(handle).trigger(processingTime=f"{args.interval} seconds")
             .option("checkpointLocation", (lake / "checkpoints").resolve().as_uri()).start())
    print(f"Streaming {stream.INPUT} -> {lake} with {', '.join(methods)} (primary: {primary})", flush=True)
    try:
        if args.run_seconds:
            query.awaitTermination(args.run_seconds)
        else:
            query.awaitTermination()
    finally:
        query.stop()
        producer.flush(10)
        spark.stop()
