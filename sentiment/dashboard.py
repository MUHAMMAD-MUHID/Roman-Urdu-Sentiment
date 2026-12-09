import csv
import json
import logging
from collections import deque
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Lock, Thread
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from . import scoring, stream
from .dataset import ROOT
from .text import ALIASES, LABELS, duplicate_key, normalize, tokens

ASSETS = ROOT / "sentiment/web"
EVALUATION = ROOT / "artifacts/evaluation"
ANNOTATION = ROOT / "artifacts/annotation"
LAKE_SUMMARY = ROOT / "artifacts/lake/summary.json"
MAX_TEXT = 800
MODEL_LOCK = Lock()
FILES = {
    "/": (ASSETS / "index.html", "text/html; charset=utf-8", False),
    "/style.css": (ASSETS / "style.css", "text/css; charset=utf-8", False),
    "/app.js": (ASSETS / "app.js", "text/javascript; charset=utf-8", False),
    "/files/errors.csv": (EVALUATION / "errors.csv", "text/csv; charset=utf-8", True),
    **{f"/fonts/{font.name}": (font, "font/woff2", False) for font in (ASSETS / "fonts").glob("*.woff2")},
}


class KafkaFeed:
    def __init__(self, broker):
        self.broker = broker
        self.closed = Event()
        self.lock = Lock()
        self.events = deque(maxlen=40)
        self.status = "connecting"
        self.thread = Thread(target=self.watch, daemon=True)

    def snapshot(self):
        with self.lock:
            return {"status": self.status, "broker": self.broker, "events": list(self.events)}

    def set_status(self, status):
        with self.lock:
            self.status = status

    def watch(self):
        try:
            from confluent_kafka import Consumer, KafkaException
        except ImportError:
            self.set_status("unavailable")
            return
        consumer = Consumer({"bootstrap.servers": self.broker, "group.id": f"dashboard-{uuid4()}",
                             "auto.offset.reset": "earliest", "enable.auto.commit": False,
                             "log_level": 0})
        consumer.subscribe([stream.OUTPUT])
        next_check = 0
        try:
            while not self.closed.is_set():
                if monotonic() >= next_check:
                    next_check = monotonic() + 4
                    try:
                        metadata = consumer.list_topics(timeout=1)
                        topic = metadata.topics.get(stream.OUTPUT)
                        self.set_status("connected" if topic and not topic.error else "setup")
                    except KafkaException:
                        self.set_status("offline")
                message = consumer.poll(0.5)
                if message is None or message.error():
                    continue
                try:
                    payload = json.loads(message.value())
                except (TypeError, ValueError):
                    continue
                if (not isinstance(payload, dict) or payload.get("sentiment") not in LABELS
                        or not isinstance(payload.get("text"), str) or not isinstance(payload.get("id"), str)):
                    continue
                votes = payload.get("predictions")
                votes = {m: v for m, v in votes.items() if v in LABELS} if isinstance(votes, dict) else None
                _, timestamp = message.timestamp()
                received = datetime.fromtimestamp(timestamp / 1000, timezone.utc) if timestamp > 0 else None
                with self.lock:
                    self.events.appendleft({"id": payload["id"], "text": payload["text"],
                                            "sentiment": payload["sentiment"], "offset": message.offset(),
                                            "partition": message.partition(),
                                            "predictions": votes,
                                            "time": received.isoformat() if received else None})
        finally:
            consumer.close()


def lake_summary():
    try:
        return json.loads(LAKE_SUMMARY.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def analyze(text, method):
    started = perf_counter()
    if method in ("transformer", "finetuned"):
        with MODEL_LOCK:
            label, = scoring.classify([text], method)
    else:
        label, = scoring.classify([text], method)
    return {"sentiment": label, "ms": round((perf_counter() - started) * 1000)}


def analyze_all(text):
    methods = scoring.available()
    with ThreadPoolExecutor(len(methods)) as pool:
        futures = {method: pool.submit(analyze, text, method) for method in methods}
    results = {}
    for method, future in futures.items():
        try:
            results[method] = future.result()
        except Exception:
            logging.exception("Inference failed for %s", method)
            results[method] = {"error": "This method could not run."}
    return results


def benchmark():
    report = json.loads((EVALUATION / "evaluation.json").read_text(encoding="utf-8"))
    review_path = EVALUATION / "uci-review.json"
    reviews = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}
    with (EVALUATION / "predictions.csv").open(encoding="utf-8-sig", newline="") as source:
        examples = []
        for row in csv.DictReader(source):
            review = reviews.get(row["id"])
            if row["set"] == "challenge" or (review and any(
                row.get(model) and row[model] != row["label"] for model in ("lexicon", "spark", "spark_silver", "transformer", "transformer_ft", "transformer_ft_silver",
                "transformer_ft_large")
            )):
                examples.append({**row, **(review or {})})
    try:
        stats = json.loads((EVALUATION / "stats.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stats = None
    agreement_path = ANNOTATION / "agreement.json"
    agreement = json.loads(agreement_path.read_text(encoding="utf-8")) if agreement_path.exists() else None
    if agreement is not None:
        agreement = {key: agreement[key] for key in ("items", "percent_agreement", "cohens_kappa", "annotators")
                     if key in agreement}
    return {"report": report, "examples": examples, "agreement": agreement, "stats": stats,
            "methods": scoring.available()}


class DashboardHandler(BaseHTTPRequestHandler):
    def respond(self, status, body, content_type, download=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        self.wfile.write(body)

    def json_response(self, data, status=HTTPStatus.OK):
        self.respond(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        path = urlsplit(self.path).path
        try:
            if path in FILES:
                file, content_type, download = FILES[path]
                self.respond(HTTPStatus.OK, file.read_bytes(), content_type, file.name if download else None)
            elif path == "/api/benchmark":
                self.json_response(benchmark())
            elif path == "/api/methods":
                self.json_response({"methods": scoring.available()})
            elif path == "/api/kafka":
                self.json_response({**self.server.feed.snapshot(), "summary": lake_summary()})
            else:
                self.json_response({"error": "Page not found."}, HTTPStatus.NOT_FOUND)
        except FileNotFoundError:
            self.json_response({"error": "This file is missing. Run the setup commands in the README."},
                               HTTPStatus.NOT_FOUND)

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in {"/api/analyze", "/api/kafka"}:
            self.json_response({"error": "Page not found."}, HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 12000:
                raise ValueError("Send a JSON request under 12 KB.")
            data = json.loads(self.rfile.read(length))
            text = data.get("text") if isinstance(data, dict) else None
            if not isinstance(text, str) or len(text) > MAX_TEXT or not duplicate_key(text):
                raise ValueError(f"Enter some text with at least one word and at most {MAX_TEXT} characters.")
            text = text.strip()
            model = data.get("model", "lexicon")
            if path == "/api/analyze" and model not in (*scoring.METHODS, "all"):
                raise ValueError("Choose a supported model.")
        except (TypeError, ValueError) as error:
            self.json_response({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            return
        if path == "/api/kafka":
            if self.server.feed.snapshot()["status"] != "connected":
                self.json_response({"error": "Connect Kafka and create the topics first."}, HTTPStatus.SERVICE_UNAVAILABLE)
                return
            key = str(uuid4())
            try:
                stream.send(stream.producer(self.server.feed.broker), stream.INPUT, key, {"id": key, "text": text})
            except Exception:
                logging.exception("Kafka publish failed")
                self.json_response({"error": "Kafka could not confirm delivery."}, HTTPStatus.SERVICE_UNAVAILABLE)
                return
            self.json_response({"id": key}, HTTPStatus.ACCEPTED)
            return
        edits = [{"from": word, "to": ALIASES[word]} for word in dict.fromkeys(tokens(text)) if word in ALIASES]
        if model == "all":
            self.json_response({"results": analyze_all(text), "model": "all", "original": text,
                                "normalized": " ".join(normalize(text)), "edits": edits})
            return
        try:
            sentiment = analyze(text, model)["sentiment"]
        except Exception:
            logging.exception("Dashboard inference failed")
            self.json_response({"error": "That model could not run. Check the local setup and retry."},
                               HTTPStatus.SERVICE_UNAVAILABLE)
            return
        self.json_response({"sentiment": sentiment, "model": model, "original": text, "normalized": " ".join(normalize(text)),
                            "edits": edits})

    def log_request(self, code="-", size="-"):
        if str(code) not in {"200", "202"}:
            super().log_request(code, size)


def run_dashboard(args):
    with ThreadingHTTPServer((args.host, args.port), DashboardHandler) as server:
        server.feed = KafkaFeed(args.broker)
        server.feed.thread.start()
        print(f"Roman Urdu Sentiment Lab at http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        finally:
            server.feed.closed.set()
            server.feed.thread.join(timeout=3)
