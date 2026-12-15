import http.client
import json
import threading
import unittest

from web_app import BODY_BYTES, CORPUS_BYTES, LocalSearchServer


def jsonl(*rows):
    return "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)


X = {"id": "x", "title": "索引结构", "text": "倒排索引结构", "english": "lattice routing"}
Y = {"id": "y", "title": "缓存策略", "text": "分层缓存"}


class BrowserAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = LocalSearchServer(0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join(timeout=2)
        cls.server.server_close()

    def request(self, method, path, body=None, **overrides):
        headers = {"Origin": self.server.url, "Content-Type": "application/json"}
        headers.update(overrides)
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            connection.request(method, path, body, headers)
            result = connection.getresponse()
            content = result.read()
            kind = result.getheader("Content-Type")
            return result.status, result.headers, json.loads(content) if kind.startswith("application/json") else content
        finally:
            connection.close()

    def post(self, corpus, query, mode="hybrid", k=5):
        return self.request("POST", "/search", json.dumps(dict(corpus=corpus, query=query, mode=mode, k=k)))

    def test_assets_available_same_origin_no_cache(self):
        for path, mime in (("/", "text/html"), ("/style.css", "text/css"), ("/app.js", "text/javascript")):
            code, hdr, content = self.request("GET", path)
            self.assertEqual(code, 200)
            self.assertTrue(hdr["Content-Type"].startswith(mime))
            self.assertIn("frame-ancestors 'none'", hdr["Content-Security-Policy"])
            self.assertEqual(hdr["Cache-Control"], "no-store")
            self.assertTrue(content)
        self.assertEqual(self.request("GET", "/search")[0], 404)
        self.assertEqual(self.request("GET", "/.git/config")[0], 404)

    def test_native_and_translation_source_evidence(self):
        for q, mode, matches in (("索引", "native", ["索引"]), ("lattice routing", "translation", ["lattice", "routing"])):
            code, _, data = self.post(jsonl(X, Y), q, mode)
            self.assertEqual((code, data["status"], data["documents"], data["usable_english"]), (200, "ok", 2, 1))
            [hit] = data["results"]
            self.assertEqual((hit["id"], hit["text"], hit["english"]), ("x", X["text"], X["english"]))
            self.assertEqual(hit["evidence"][mode]["matches"], matches)

    def test_hybrid_fuses_both_channels(self):
        code, _, data = self.post(jsonl(X, Y), "索引 routing")
        self.assertEqual(code, 200)
        [hit] = data["results"]
        self.assertEqual(set(hit["evidence"]), {"native", "translation"})
        self.assertAlmostEqual(hit["score"], 2 / 61)

    def test_empty_translation_and_no_match_are_distinct(self):
        for corpus in (jsonl(Y), jsonl(dict(Y, english="the and"))):
            _, _, data = self.post(corpus, "lattice routing", "translation")
            self.assertEqual(data["status"], "translation_unavailable")
            _, _, data = self.post(corpus, "缓存", "hybrid")
            hits = data["results"]
            self.assertEqual([h["id"] for h in hits], ["y"])
        _, _, data = self.post(jsonl(X, Y), "volcanic ash", "hybrid")
        self.assertEqual(data["status"], "no_lexical_match")

    def test_duplicate_line_and_private_content_not_echoed(self):
        other = dict(X, id="private-id")
        code, _, data = self.post(jsonl(other, other), "索引")
        self.assertEqual((code, data["status"], data["line"], data["detail"]),
                         (400, "invalid_corpus", 2, "duplicate ID"))
        self.assertNotIn("private-id", repr(data))

    def test_invalid_corpus_and_utf8(self):
        for bad in ("", "not JSON", jsonl({"id": "z", "title": 7, "text": "data"}), '{"id":"q","title":"good","text":"\\ud800"}'):
            code, _, data = self.post(bad, "索引")
            self.assertEqual((code, data["status"]), (400, "invalid_corpus"), bad)
        code, _, data = self.request("POST", "/search", b'\xff')
        self.assertEqual((code, data["status"]), (400, "invalid_request"))

    def test_duplicate_members_are_rejected_and_valid_pairs_survive(self):
        duplicate = '{"id":"wrong","id":"accepted","title":"router","text":"route"}'
        code, _, data = self.post(jsonl(X) + "\n" + duplicate, "router")
        self.assertEqual((code, data["status"], data["line"], data["detail"]),
                         (400, "invalid_corpus", 2, "duplicate field name"))
        good = '{"id":"paired","title":"router","text":"route \\ud83d\\ude03"}'
        code, _, data = self.post(good, "router", "native")
        self.assertEqual((code, data["results"][0]["text"]), (200, "route 😃"))

    def test_request_limits(self):
        self.assertEqual(self.post("a" * (CORPUS_BYTES + 1), "a")[0], 413)
        self.assertEqual(self.post(jsonl(dict(X, text="a" * 12001)), "a")[0], 413)
        rows = jsonl(*(dict(Y, id=str(n)) for n in range(2501)))
        self.assertEqual(self.post(rows, "cache")[2]["line"], 2501)
        self.assertEqual(self.request("POST", "/search", b"", **{"Content-Length": str(BODY_BYTES + 1)})[0], 413)
        for params in ((" ", "native", 5), ("x" * 301, "native", 5), ("x", [], 5), ("x", "native", True), ("x", "native", 21)):
            self.assertEqual(self.post(jsonl(X), *params)[0], 400)

    def test_only_exact_origin_and_host_accepted(self):
        self.assertEqual(self.request("GET", "/", Host="evil.test")[0], 403)
        self.assertEqual(self.request("POST", "/search", b"{}", Origin="http://evil.test")[0], 403)
        self.assertEqual(self.request("POST", "/search", b"{}", Origin="null")[0], 403)
        self.assertEqual(self.request("POST", "/search", b"{}", **{"Content-Type": "text/plain"})[0], 415)

    def test_new_request_never_reuses_previous_corpus(self):
        first = self.post(jsonl(X), "索引")[2]
        second = self.post(jsonl(Y), "索引")[2]
        self.assertEqual(first["status"], "ok")
        self.assertEqual(second["status"], "no_lexical_match")


if __name__ == "__main__":
    unittest.main()
