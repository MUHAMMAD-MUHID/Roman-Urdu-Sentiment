"""Blind labeling page for one annotator: python -m sentiment annotate a

The page shows one message at a time and saves each choice to disk. It serves nothing but the
sheet's own IDs and texts, so an annotator cannot see source labels or model predictions.
"""
import csv
import json
import logging
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from .dataset import ROOT
from .text import LABELS

ASSETS = ROOT / "sentiment/web"
PAGES = {
    "/": ("annotate.html", "text/html; charset=utf-8"),
    "/annotate.js": ("annotate.js", "text/javascript; charset=utf-8"),
    "/style.css": ("annotate.css", "text/css; charset=utf-8"),
}


def display_text(text):
    """Undo the apostrophe that spreadsheet-safe export adds before = + - @."""
    return text[1:] if text[:1] == "'" and text[1:2] in ("=", "+", "-", "@") else text


class Sheet:
    def __init__(self, source, completed):
        self.completed = Path(completed)
        self.lock = Lock()
        with Path(source).open(encoding="utf-8-sig", newline="") as handle:
            self.rows = [{"id": row["id"], "text": row["text"]} for row in csv.DictReader(handle)]
        if not self.rows or len({row["id"] for row in self.rows}) != len(self.rows):
            raise ValueError(f"{source}: expected a nonempty sheet with unique IDs")
        self.labels = {}
        if self.completed.is_file():
            with self.completed.open(encoding="utf-8-sig", newline="") as handle:
                known = {row["id"] for row in self.rows}
                for row in csv.DictReader(handle):
                    if row["id"] in known and row["label"].strip().lower() in LABELS:
                        self.labels[row["id"]] = row["label"].strip().lower()

    def items(self):
        return [{"id": row["id"], "text": display_text(row["text"])} for row in self.rows]

    def progress(self):
        return {"done": len(self.labels), "total": len(self.rows)}

    def set_label(self, item_id, label):
        if item_id not in {row["id"] for row in self.rows}:
            raise ValueError("Unknown message")
        if label not in LABELS and label != "":
            raise ValueError("Choose positive, neutral or negative")
        with self.lock:
            if label:
                self.labels[item_id] = label
            else:
                self.labels.pop(item_id, None)
            self.write()
        return self.progress()

    def write(self):
        self.completed.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.completed.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=["id", "text", "label"])
            writer.writeheader()
            writer.writerows({**row, "label": self.labels.get(row["id"], "")} for row in self.rows)
        temporary.replace(self.completed)


class AnnotationHandler(BaseHTTPRequestHandler):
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
        sheet = self.server.sheet
        if path in PAGES:
            name, content_type = PAGES[path]
            self.respond(HTTPStatus.OK, (ASSETS / name).read_bytes(), content_type)
        elif path == "/api/sheet":
            self.json_response({"annotator": self.server.annotator, "items": sheet.items(),
                                "labels": sheet.labels, **sheet.progress()})
        elif path == "/download.csv":
            sheet.write()
            self.respond(HTTPStatus.OK, sheet.completed.read_bytes(), "text/csv; charset=utf-8",
                         download=f"annotator-{self.server.annotator}.csv")
        else:
            self.json_response({"error": "Page not found."}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/label":
            self.json_response({"error": "Page not found."}, HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 2000:
                raise ValueError("Send a small JSON request.")
            data = json.loads(self.rfile.read(length))
            progress = self.server.sheet.set_label(str(data.get("id", "")), str(data.get("label", "")).lower())
        except (TypeError, ValueError) as error:
            self.json_response({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            return
        except OSError:
            logging.exception("Could not save the label")
            self.json_response({"error": "The label could not be saved to disk."}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self.json_response(progress)

    def log_request(self, code="-", size="-"):
        if str(code) not in {"200"}:
            super().log_request(code, size)


def make_server(annotator, source, completed, host="127.0.0.1", port=8001):
    server = ThreadingHTTPServer((host, port), AnnotationHandler)
    server.sheet = Sheet(source, completed)
    server.annotator = annotator
    return server


def run(args):
    source = Path(args.sheets) / f"annotator-{args.annotator}.csv"
    completed = Path(args.completed) / f"annotator-{args.annotator}.csv"
    if not source.is_file():
        raise SystemExit(f"{source} not found. Run: python -m sentiment annotation-sample --include-challenge "
                         f"--out {args.sheets}")
    with make_server(args.annotator, source, completed, args.host, args.port) as server:
        progress = server.sheet.progress()
        print(f"Annotator {args.annotator.upper()}: {progress['done']} of {progress['total']} labeled so far.\n"
              f"Open http://{args.host}:{server.server_port}  (Ctrl+C to stop; every label is saved immediately)\n"
              f"Labels are written to {completed}", flush=True)
        try:
            server.serve_forever()
        finally:
            print("Stopped. Progress is saved.", flush=True)
