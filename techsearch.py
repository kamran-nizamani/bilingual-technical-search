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
# Technical profile uses Unicode 17.0 Unified_Ideograph code-point ranges.
# https://www.unicode.org/Public/17.0.0/ucd/PropList.txt
# The legacy benchmark regex above is deliberately unchanged. Explicit
# ranges avoid relying on the Unicode database version bundled with Python
# for membership (normalization still uses the runtime's Unicode data).
_TECH_HAN = (
    r"\u3400-\u4dbf\u4e00-\u9fff\ufa0e-\ufa0f\ufa11\ufa13-\ufa14"
    r"\ufa1f\ufa21\ufa23-\ufa24\ufa27-\ufa29"
    r"\U00020000-\U0002a6df\U0002a700-\U0002b81d\U0002b820-\U0002cead"
    r"\U0002ceb0-\U0002ebe0\U0002ebf0-\U0002ee5d"
    r"\U00030000-\U0003134a\U00031350-\U00033479"
)
# Opt-in exact language symbols. Keep the historical benchmark lexer unchanged.
_LANGUAGE_LITERAL = r"(?:c\+\+|[cf]#)[0-9]*(?![a-z0-9_+#])"
# Do not let a preceding compound absorb the first letter of a protected
# language token (e.g. modern-C++, interop.C#). The same boundary rules
# still exclude embedded identifiers such as foo_c++ and C++ish.
_TECH_PART = re.compile(
    rf"(?P<han>[{_TECH_HAN}]+)|(?P<language>(?<![a-z0-9_]){_LANGUAGE_LITERAL})"
    rf"|[a-z0-9]+(?:(?![.+-]{_LANGUAGE_LITERAL})[._+-][a-z0-9]+)*"
)
_LANGUAGE_BASE = re.compile(r"c\+\+|[cf]#")
TOKENIZERS = ("legacy", "technical")
_HAN_START = re.compile(rf"^[{_HAN}]")
_STOP = frozenset("a an and are as at be by for from how i in is it of on or that the to was what when where which with".split())

def normalized(s):
    return unicodedata.normalize("NFKC", s).casefold()

def tokens(s, tokenizer="legacy"):
    if tokenizer not in TOKENIZERS:
        raise ValueError("invalid tokenizer")
    pattern = _TECH_PART if tokenizer == "technical" else _PART
    for m in pattern.finditer(normalized(s)):
        t = m.group()
        if tokenizer == "technical" and m.group("language"):
            yield t
            # A version spelling is searchable both by its exact literal and
            # by the language. Do not emit a bare numeric version as evidence.
            base = _LANGUAGE_BASE.match(t).group()
            if base != t:
                yield base
        elif (m.group("han") if tokenizer == "technical" else _HAN_START.match(t)):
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

def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def validate_unicode(value, field):
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError(f"invalid Unicode in {field}: unpaired surrogate") from exc


def validate_document(doc):
    for field in ("id", "title", "text", "english"):
        value = getattr(doc, field)
        if field != "english" and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{field} must be a nonblank string")
        validate_unicode(value, field)


def documents(path):
    seen = set()
    # TextIO may decode multiple lines at once. Preserve malformed bytes
    # until their own line is reached so errors identify the actual row,
    # retaining universal newline handling without accepting lossy text.
    with Path(path).open(encoding="utf-8", errors="surrogateescape") as f:
        for number, line in enumerate(f, 1):
            try:
                try:
                    line.encode("utf-8", errors="strict")
                except UnicodeEncodeError as exc:
                    raise ValueError("invalid UTF-8") from exc
                try:
                    raw = json.loads(line, object_pairs_hook=unique_fields)
                except RecursionError as exc:
                    raise ValueError("JSON nesting too deep for a flat corpus record") from exc
                if not isinstance(raw, dict) or not {"id", "title", "text"} <= raw.keys() or raw.keys() - {"id","title","text","english"}:
                    raise ValueError("expected id, title, text, and optionally english")
                doc = Document(**raw)
                validate_document(doc)
                if doc.id in seen:
                    raise ValueError(f"duplicate ID {doc.id!r}")
                seen.add(doc.id)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            yield doc
        if not seen:
            raise ValueError(f"{path}: corpus is empty")

class BM25:
    def __init__(self, docs, channel, tokenizer="legacy"):
        if tokenizer not in TOKENIZERS:
            raise ValueError("invalid tokenizer")
        self.tokenizer = tokenizer
        self.postings = defaultdict(dict)
        self.lengths = {}
        for d in docs:
            text = d.title + " " + d.text if channel == "native" else d.english
            counts = Counter(tokens(text, self.tokenizer))
            if counts:
                self.lengths[d.id] = sum(counts.values())
                for token, tf in counts.items():
                    self.postings[token][d.id] = tf
        self.n = len(self.lengths)
        self.avg = sum(self.lengths.values()) / self.n if self.n else 1

    def rank(self, query, top):
        scores = defaultdict(float)
        hits = defaultdict(list)
        for token in sorted(set(tokens(query, self.tokenizer))):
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
    def __init__(self, docs, tokenizer="legacy"):
        if tokenizer not in TOKENIZERS:
            raise ValueError("invalid tokenizer")
        self.docs = {}
        for doc in docs:
            # Direct API callers can bypass the JSONL loader.
            validate_document(doc)
            if doc.id in self.docs:
                raise ValueError(f"duplicate ID {doc.id!r}")
            self.docs[doc.id] = doc
        if not self.docs:
            raise ValueError("corpus is empty")
        self.native = BM25(self.docs.values(), "native", tokenizer)
        self.translation = BM25(self.docs.values(), "translation", tokenizer)

    def search(self, query, mode="hybrid", k=5):
        validate_unicode(query, "query")
        if not query.strip():
            raise ValueError("query must be nonblank")
        if mode not in MODES or type(k) is not int or not 1 <= k <= 100:
            raise ValueError("invalid mode or result count")
        if mode == "translation" and not self.translation.n:
            raise ValueError("no usable English translations in corpus")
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

def print_json(data):
    # Preserve readable Unicode on capable streams. On legacy Windows
    # code pages or restricted pipes, escape JSON instead of failing or
    # allowing a lossy stream errors handler to replace or drop evidence.
    rendered = json.dumps(data, indent=2, ensure_ascii=False)
    encoding = sys.stdout.encoding
    if encoding:
        try:
            rendered.encode(encoding, errors="strict")
        except UnicodeEncodeError:
            rendered = json.dumps(data, indent=2, ensure_ascii=True)
    print(rendered)

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", help="UTF-8 JSONL containing id, title, text, and optional english")
    p.add_argument("query")
    p.add_argument("--mode", choices=MODES, default="hybrid")
    p.add_argument("--tokenizer", choices=TOKENIZERS, default="legacy", help="technical preserves C++, C# and F# terms; legacy reproduces published audit")
    p.add_argument("-k", type=int, default=5)
    args = p.parse_args(argv)
    if not args.query.strip():
        p.error("query must be nonblank")
    try:
        # POSIX argv may contain surrogateescaped bytes; reject before
        # reading/indexing the corpus, and never echo them into JSON output.
        validate_unicode(args.query, "query")
        engine = Engine(documents(args.corpus), tokenizer=args.tokenizer)
        results = engine.search(args.query, args.mode, args.k)
        print_json({"query": args.query, "mode": args.mode, "tokenizer": args.tokenizer,
                    "status": "ok" if results else "no_lexical_match", "results": results})
        return 0
    except (ValueError, OSError) as exc:
        print(f"techsearch: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
