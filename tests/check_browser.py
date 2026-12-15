"""Optional Chromium acceptance check; see README for setup."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web_app import LocalSearchServer


def run(page, root):
    errors = []
    external = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("request", lambda req: external.append(req.url) if not req.url.startswith(root + "/") else None)
    page.goto(root + "/")
    expect(page.get_by_role("heading", name="Bilingual Technical Search")).to_be_visible()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "my-corpus.jsonl"
        x = {"id": "x", "title": "索引结构", "text": "倒排索引结构 <img src=x id=not-an-image>", "english": "lattice routing"}
        y = {"id": "y", "title": "缓存策略", "text": "分层缓存"}

        def choose(*rows):
            path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
            page.get_by_label("UTF-8 JSONL file").set_input_files(str(path))

        def submit(text, mode, expected):
            page.get_by_label("Query").fill(text)
            page.get_by_label("Search mode").select_option(mode)
            page.get_by_role("button", name="Search corpus").click()
            expect(page.get_by_role("status")).to_have_text(expected)

        choose(x, y)
        submit("索引", "native", "1 result(s).")
        expect(page.get_by_text("Original (rank 1): 索引")).to_be_visible()
        expect(page.get_by_text(x["text"], exact=True)).to_be_visible()
        expect(page.locator("#not-an-image")).to_have_count(0)
        submit("lattice routing", "translation", "1 result(s).")
        expect(page.get_by_text("Supplied English (rank 1): lattice, routing")).to_be_visible()
        expect(page.get_by_text(x["english"], exact=True)).to_be_visible()
        submit("volcanic ash", "hybrid", "No lexical matches for this query.")
        expect(page.get_by_role("article")).to_have_count(0)
        choose(y)
        submit("lattice routing", "translation", "No usable English translations in this corpus.")
        submit("缓存", "hybrid", "1 result(s).")
        expect(page.get_by_text("Not supplied.", exact=True)).to_be_visible()
        choose(x, x)
        submit("索引", "native", "Line 2: duplicate ID")
        expect(page.get_by_role("article")).to_have_count(0)
        invalid = path.with_name("invalid.jsonl")
        invalid.write_bytes(b"\xff")
        page.get_by_label("UTF-8 JSONL file").set_input_files(str(invalid))
        submit("索引", "native", "Could not read this file as UTF-8.")
        huge = path.with_name("oversized.jsonl")
        huge.write_bytes(b"a" * (512 * 1024 + 1))
        page.get_by_label("UTF-8 JSONL file").set_input_files(str(huge))
        submit("索引", "native", "File exceeds the 512 KiB limit.")
        choose(x, y)
        submit("索引 routing", "hybrid", "1 result(s).")
        expect(page.get_by_text("Supplied English (rank 1): routing")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth"), "horizontal overflow"

    assert not errors, errors
    assert not external, external


def main():
    with LocalSearchServer(0) as server, sync_playwright() as p:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        chromium = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
        try:
            for width in (360, 1366):
                page = chromium.new_page(viewport={"width": width, "height": 900})
                run(page, server.url)
                page.close()
                print(f"{width}px: real-file browser workflow passed")
        finally:
            chromium.close()
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
