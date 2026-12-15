"""Loopback browser workspace for the offline search engine."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import StringIO
import json
from pathlib import Path

from techsearch import CorpusFormatError, Engine, MODES, parse_documents

CORPUS_BYTES = 512 * 1024
BODY_BYTES = 6 * CORPUS_BYTES + 8192
MAX_DOCS = 2500
MAX_QUERY = 300
FIELD_LIMITS = {"id": 200, "title": 500, "text": 12000, "english": 12000}
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
ASSET_DIR = Path(__file__).resolve().with_name("web")


def response(status, detail, **data):
    return {"status": status, "detail": detail, **data}


def search(payload):
    if not isinstance(payload, dict) or set(payload) != {"corpus", "query", "mode", "k"}:
        return 400, response("invalid_request", "Expected corpus, query, mode, and result limit.")
    corpus, query, mode, k = (payload[key] for key in ("corpus", "query", "mode", "k"))
    if not isinstance(corpus, str):
        return 400, response("invalid_corpus", "Choose a UTF-8 JSONL file.")
    if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY:
        return 400, response("invalid_query", "Enter a query of 1 to 300 characters.")
    if not isinstance(mode, str) or mode not in MODES or type(k) is not int or not 1 <= k <= 20:
        return 400, response("invalid_request", "Choose a search mode and 1 to 20 results.")
    try:
        if len(corpus.encode("utf-8")) > CORPUS_BYTES:
            return 413, response("invalid_corpus", "File exceeds the 512 KiB limit.")
        query.encode("utf-8")
    except UnicodeEncodeError:
        return 400, response("invalid_request", "Use valid Unicode input.")
    docs = []
    try:
        for line, doc in enumerate(parse_documents(StringIO(corpus, newline=None), "corpus"), 1):
            if line > MAX_DOCS:
                return 413, response("invalid_corpus", "The file has more than 2,500 records.", line=line)
            for field, maximum in FIELD_LIMITS.items():
                value = getattr(doc, field)
                if len(value) > maximum:
                    return 413, response("invalid_corpus", f"{field} is longer than {maximum} characters.", line=line)
                try:
                    value.encode("utf-8")
                except UnicodeEncodeError:
                    return 400, response("invalid_corpus", "A field contains invalid Unicode.", line=line)
            docs.append(doc)
    except CorpusFormatError as exc:
        return 400, response("invalid_corpus", exc.reason, line=exc.line)
    engine = Engine(docs)
    summary = {"documents": len(docs), "usable_english": engine.translation.n, "mode": mode}
    if mode == "translation" and engine.translation.n == 0:
        return 200, response("translation_unavailable", "No usable English translations in this corpus.", **summary, results=[])
    results = engine.search(query, mode, k)
    for result in results:
        doc = engine.docs[result["id"]]
        result["text"], result["english"] = doc.text, doc.english
    status = "ok" if results else "no_lexical_match"
    detail = f"{len(results)} result(s)." if results else "No lexical matches for this query."
    return 200, response(status, detail, **summary, results=results)


class LocalSearchServer(HTTPServer):
    def __init__(self, port=8000):
        super().__init__(("127.0.0.1", port), Handler)
        self.authority = f"127.0.0.1:{self.server_port}"
        self.url = f"http://{self.authority}"

    def get_request(self):
        sock, address = super().get_request()
        sock.settimeout(6)
        return sock, address

    def handle_error(self, request, client_address):
        # Do not log request details or local corpus contents.
        pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_bytes(self, status, data, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, payload):
        self.send_bytes(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                        "application/json; charset=utf-8")

    def allowed_host(self):
        return self.headers.get_all("Host") == [self.server.authority]

    def do_GET(self):
        if not self.allowed_host():
            self.send_json(403, response("forbidden", "Open the loopback address printed by the app."))
        elif self.path not in ASSETS:
            self.send_json(404, response("not_found", "Page not found."))
        else:
            filename, mime = ASSETS[self.path]
            self.send_bytes(200, (ASSET_DIR / filename).read_bytes(), mime)

    def do_POST(self):
        if not self.allowed_host() or self.headers.get_all("Origin") != [self.server.url]:
            return self.send_json(403, response("forbidden", "Only requests from the local browser workspace are accepted."))
        if self.path != "/search":
            return self.send_json(404, response("not_found", "Page not found."))
        if self.headers.get("Content-Type") != "application/json" or self.headers.get("Transfer-Encoding"):
            return self.send_json(415, response("invalid_request", "Send a JSON request with a fixed length."))
        sizes = self.headers.get_all("Content-Length", [])
        if len(sizes) != 1 or len(sizes[0]) > 10 or not sizes[0].isascii() or not sizes[0].isdigit():
            return self.send_json(400, response("invalid_request", "Invalid request length."))
        size = int(sizes[0])
        if size > BODY_BYTES:
            return self.send_json(413, response("invalid_corpus", "Request exceeds the local workspace limit."))
        try:
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError("incomplete body")
            payload = json.loads(data.decode("utf-8"))
        except (ValueError, RecursionError, TimeoutError):
            return self.send_json(400, response("invalid_request", "Could not read the JSON request as UTF-8."))
        self.send_json(*search(payload))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="local port (default: 8000)")
    args = parser.parse_args()
    with LocalSearchServer(args.port) as server:
        print(f"Bilingual Technical Search: {server.url}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
