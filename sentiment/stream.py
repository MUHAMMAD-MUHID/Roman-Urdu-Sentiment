import json
import sys
from uuid import uuid4

from .scoring import classify
from .text import duplicate_key

INPUT = "roman-urdu-text"
OUTPUT = "roman-urdu-predictions"
DEAD = "roman-urdu-invalid"


def init_topics(args):
    from confluent_kafka import KafkaException
    from confluent_kafka.admin import AdminClient, NewTopic
    from confluent_kafka import KafkaError

    admin = AdminClient({"bootstrap.servers": args.broker})
    topics = [NewTopic(topic, num_partitions=1, replication_factor=1) for topic in (INPUT, OUTPUT, DEAD)]
    for name, future in admin.create_topics(topics, request_timeout=15).items():
        try:
            future.result()
        except KafkaException as exc:
            if exc.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise
        print(name)


def producer(broker):
    from confluent_kafka import Producer

    return Producer({"bootstrap.servers": broker, "message.timeout.ms": 10000})


def send(client, topic, key, payload):
    errors = []

    def delivery(error, _message):
        if error is not None:
            errors.append(error)

    client.produce(topic, key=key, value=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   on_delivery=delivery)
    if client.flush(12) or errors:
        raise RuntimeError(f"Delivery to {topic} failed: {errors}")


def send_many(client, topic, items):
    """Produce (key, payload) pairs, then wait once for every acknowledgement."""
    errors = []

    def delivery(error, _message):
        if error is not None:
            errors.append(error)

    for key, payload in items:
        while True:
            try:
                client.produce(topic, key=key, value=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                               on_delivery=delivery)
                break
            except BufferError:
                client.poll(0.1)
        client.poll(0)
    if client.flush(60) or errors:
        raise RuntimeError(f"Delivery to {topic} failed: {errors[:3]}")


def publish(args):
    client = producer(args.broker)
    texts = [args.text] if args.text is not None else sys.stdin
    for text in texts:
        text = text.strip()
        if text:
            key = str(uuid4())
            send(client, INPUT, key, {"id": key, "text": text})
            print(key, flush=True)


def load_test(args):
    """Replay corpus text into the input topic as fast as the broker accepts it."""
    import random
    from time import perf_counter

    from .dataset import load
    from .silver import PATH, load_silver

    rows = [row["text"] for row in load()[0]]
    if PATH.is_file():
        rows += [row["text"] for row in load_silver()[0]]
    texts = random.Random(42).choices(rows, k=args.count)
    client = producer(args.broker)
    errors = []
    started = perf_counter()
    for text in texts:
        key = str(uuid4())
        while True:
            try:
                client.produce(INPUT, key=key, value=json.dumps({"id": key, "text": text}, ensure_ascii=False).encode("utf-8"),
                               on_delivery=lambda error, _message: errors.append(error) if error else None)
                break
            except BufferError:
                client.poll(0.1)
        client.poll(0)
    client.flush(120)
    seconds = perf_counter() - started
    print(json.dumps({"published": args.count - len(errors), "failed": len(errors), "seconds": round(seconds, 2),
                      "events_per_second": round((args.count - len(errors)) / seconds)}))


def parse_event(raw):
    """Decode and validate one input event; raises ValueError for anything unusable."""
    event = json.loads(raw)
    if not isinstance(event, dict) or not isinstance(event.get("id"), str) or not event["id"].strip():
        raise ValueError("Expected a nonempty string id")
    if not isinstance(event.get("text"), str) or not duplicate_key(event["text"]):
        raise ValueError("Expected text with at least one word or number")
    return event


MODEL_NAMES = {"lexicon": "extended_lexicon", "spark": "spark_mllib", "transformer": "xlm_roberta_onnx",
               "finetuned": "xlm_roberta_finetuned_onnx"}


def process(message, model="lexicon"):
    event = parse_event(message.value())
    sentiment, = classify([event["text"]], model)
    return {"id": event["id"], "text": event["text"], "sentiment": sentiment, "model": MODEL_NAMES[model]}


def consume(args, show=False):
    from confluent_kafka import Consumer, KafkaException

    topic = OUTPUT if show else INPUT
    group = (args.group or f"roman-urdu-watch-{uuid4()}") if show else args.group
    consumer = Consumer({
        "bootstrap.servers": args.broker, "group.id": group,
        "auto.offset.reset": "earliest", "enable.auto.commit": False,
    })
    consumer.subscribe([topic])
    client = None if show else producer(args.broker)
    processed = 0
    try:
        while not args.limit or processed < args.limit:
            message = consumer.poll(1)
            if message is None:
                continue
            if message.error():
                raise KafkaException(message.error())
            if show:
                print(message.value().decode("utf-8"), flush=True)
            else:
                try:
                    prediction = process(message, args.model)
                except (ValueError, TypeError) as exc:
                    key = f"{message.topic()}:{message.partition()}:{message.offset()}"
                    send(client, DEAD, key, {"source": key, "error": str(exc)})
                else:
                    send(client, OUTPUT, prediction["id"], prediction)
            consumer.commit(message, asynchronous=False)
            processed += 1
    finally:
        consumer.close()
