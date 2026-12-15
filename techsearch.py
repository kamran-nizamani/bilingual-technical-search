"""Offline evidence-first lexical search over original and optional paired translations."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
import unicodedata

_HAN = r"\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002fa1f"
_PART = re.compile(rf"[{_HAN}]+|[a-z0-9]+(?:[._+-][a-z0-9]+)*")
_HAN_START = re.compile(rf"^[{_HAN}]")
_STOP = frozenset("a an and are as at be by for from how i in is it of on or that the to was what when where which with".split())

def normalized(s):
    return unicodedata.normalize("NFKC", s).casefold()

def tokens(s):
    for m in _PART.finditer(normalized(s)):
        t = m.group()
        if _HAN_START.match(t):
            if len(t) == 1:
                yield t
            else:
                yield from (t[i:i+2] for i in range(len(t)-1))
        elif t not in _STOP:
            yield t

@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    english: str = ""

class CorpusFormatError(ValueError):
    def __init__(self, source, line, reason, private_detail=None):
        self.line = line
        self.reason = reason
        where = f"{source}:{line}" if line is not None else str(source)
        super().__init__(f"{where}: {private_detail or reason}")


class DuplicateFieldError(ValueError):
    """An object repeats a field name, even if escaped differently."""


def unique_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise DuplicateFieldError()
        result[name] = value
    return result


def parse_documents(lines, source):
    """Validate corpus rows from a UTF-8 text iterator."""
    seen = set()
    for number, line in enumerate(lines, 1):
        try:
            raw = json.loads(line, object_pairs_hook=unique_fields)
        except DuplicateFieldError as exc:
            raise CorpusFormatError(source, number, "duplicate field name") from exc
        except (ValueError, RecursionError) as exc:
            raise CorpusFormatError(source, number, "invalid JSON", str(exc)) from exc
        if not isinstance(raw, dict) or not {"id", "title", "text"} <= raw.keys() or raw.keys() - {"id", "title", "text", "english"}:
            raise CorpusFormatError(source, number, "expected id, title, text, and optionally english")
        if any(not isinstance(v, str) for v in raw.values()) or any(not raw[k].strip() for k in ("id", "title", "text")):
            raise CorpusFormatError(source, number, "required fields must be nonblank strings")
        try:
            for value in raw.values():
                value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise CorpusFormatError(source, number, "A field contains invalid Unicode.") from exc
        doc = Document(**raw)
        if doc.id in seen:
            raise CorpusFormatError(source, number, "duplicate ID", f"duplicate ID {doc.id!r}")
        seen.add(doc.id)
        yield doc
    if not seen:
        raise CorpusFormatError(source, None, "corpus is empty")


def documents(path):
    with Path(path).open(encoding="utf-8") as f:
        yield from parse_documents(f, path)


class BM25:
    def __init__(self, docs, channel):
        self.postings = defaultdict(dict)
        self.lengths = {}
        for d in docs:
            text = d.title + " " + d.text if channel == "native" else d.english
            counts = Counter(tokens(text))
            if counts:
                self.lengths[d.id] = sum(counts.values())
                for token, tf in counts.items():
                    self.postings[token][d.id] = tf
        self.n = len(self.lengths)
        self.avg = sum(self.lengths.values()) / self.n if self.n else 1

    def rank(self, query, top):
        scores = defaultdict(float)
        hits = defaultdict(list)
        for token in sorted(set(tokens(query))):
            postings = self.postings.get(token)
            if not postings:
                continue
            idf = math.log1p((self.n - len(postings) + 0.5)/(len(postings) + 0.5))
            for doc_id, tf in postings.items():
                length_factor = 1.2 * (0.25 + 0.75 * self.lengths[doc_id]/self.avg)
                scores[doc_id] += idf * tf * 2.2 / (tf + length_factor)
                hits[doc_id].append(token)
        return [(i, scores[i], hits[i]) for i in sorted(scores, key=lambda i: (-scores[i], i))[:top]]

class Engine:
    def __init__(self, docs):
        self.docs = {d.id: d for d in docs}
        self.native = BM25(self.docs.values(), "native")
        self.translation = BM25(self.docs.values(), "translation")

    def search(self, query, mode="hybrid", k=5):
        if mode not in MODES or not 1 <= k <= 100:
            raise ValueError("invalid mode or result count")
        channels = ("native", "translation") if mode == "hybrid" else (mode,)
        ranked = {}
        for name in channels:
            for position, (doc_id, score, hits) in enumerate(getattr(self, name).rank(query, max(50, k)), 1):
                ranked.setdefault(doc_id, {})[name] = dict(rank=position, score=score, matches=hits)
        def total(doc_id):
            evidence = ranked[doc_id]
            if mode == "hybrid":
                return sum(1/(60 + hit["rank"]) for hit in evidence.values())
            return evidence[mode]["score"]
        order = sorted(ranked, key=lambda i: (-total(i), i))[:k]
        return [{"id": i, "title": self.docs[i].title, "score": total(i), "evidence": ranked[i]} for i in order]

MODES = ("native", "translation", "hybrid")

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", help="UTF-8 JSONL containing id, title, text, and optional english")
    p.add_argument("query")
    p.add_argument("--mode", choices=MODES, default="hybrid")
    p.add_argument("-k", type=int, default=5)
    args = p.parse_args(argv)
    if not args.query.strip():
        p.error("query must be nonblank")
    try:
        engine = Engine(documents(args.corpus))
        if args.mode == "translation" and not engine.translation.n:
            raise ValueError("no usable English translations in corpus")
        results = engine.search(args.query, args.mode, args.k)
        print(json.dumps({"query": args.query, "mode": args.mode,
                          "status": "ok" if results else "no_lexical_match",
                          "results": results}, indent=2, ensure_ascii=False))
        return 0
    except (ValueError, OSError) as exc:
        print(f"techsearch: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
