"""Run a limited, reproducible NeuCLIRTech candidate-pool audit, not a full benchmark."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

from techsearch import Document, Engine, MODES

TECH_REV = "13ed3bb9b7b4570148026c286bed7490594d944a"
CSL_REV = "69d5404fa1bb6baa80d59af2869748e05c60f8df"
SHA = {
    "eng.tsv":"68c6f621070c006c59e17737a0da9fad8560c333ea71470011a807dd2aebde7a",
    "zho.tsv":"4bf9ac87343ab7e8618879d6ecd4f699f81d03f0691cd8392057c952337e0941",
    "qrels.gains.txt":"33537f361f7b00f9489768ebed813db93f0860c1ee106d3a2af1b43a651095d4",
    "csl.jsonl.gz":"749c758e11b7e4d14f3e0d0a1e2cde4ac876fb155e8cdb8f72d2861398b0814e",
    "csl.gt.063023.jsonl.gz":"6b4a047794b176f1a39005b237cfff732d6c25100da1c92b7d0dac932e62ed52",
}
# Computing-related topics chosen from query titles before executing the comparison.
TOPICS = (202, 206, 216, 227, 232, 233, 235, 236, 250, 262, 276, 280, 284, 286, 289, 296, 300)

def verify(root):
    for filename, expected in SHA.items():
        with (root / filename).open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"{filename} differs from the pinned checksum")

def queries(path):
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        qid_text, query = line.split("\t", 1)
        qid = int(qid_text)
        if qid in found or not query.strip():
            raise ValueError(f"duplicate ID or empty query in {path}: {qid}")
        found[qid] = query
    if set(TOPICS) - found.keys():
        raise ValueError(f"{path}: a selected topic is missing")
    return found

def judgments(path):
    qrels = defaultdict(dict)
    for line in path.read_text(encoding="utf-8").splitlines():
        topic, _, doc_id, gain_text = line.split()
        qid, gain = int(topic), int(gain_text)
        if qid in TOPICS:
            if gain not in (0, 1, 3) or doc_id in qrels[qid]:
                raise ValueError(f"invalid gain or duplicate judgment for {qid}/{doc_id}")
            qrels[qid][doc_id] = gain
    if any(not any(qrels[qid].values()) for qid in TOPICS):
        raise ValueError("a selected topic has no known relevant document")
    return qrels

def corpus(path, ids):
    found = {}
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            doc_id = row["doc_id"]
            if doc_id not in ids:
                continue
            if doc_id in found:
                raise ValueError(f"duplicate document: {doc_id}")
            found[doc_id] = (row["title"], row["abstract"])
    if ids - found.keys():
        raise ValueError(f"{path}: missing {len(ids - found.keys())} judged documents")
    return found

def ndcg_at_k(order, labels, k):
    if type(k) is not int or k <= 0:
        raise ValueError("cutoff must be a positive integer")
    if len(order) != len(set(order)):
        raise ValueError("duplicate document in ranking")
    if any(type(gain) is not int or gain not in (0, 1, 3) for gain in labels.values()):
        raise ValueError("judgment gains must be 0, 1, or 3")
    if not any(labels.values()):
        raise ValueError("no known relevant documents")
    actual = [labels.get(i, 0) for i in order[:k]]
    ideal = sorted(labels.values(), reverse=True)[:k]
    dcg = lambda gains: sum(gain / math.log2(idx+2) for idx, gain in enumerate(gains))
    return dcg(actual)/dcg(ideal)

def measurements(order, labels, k=10):
    ndcg = ndcg_at_k(order, labels, k)
    actual = [labels.get(i, 0) for i in order[:k]]
    return {f"ndcg@{k}": ndcg,
            f"known_recall@{k}": sum(gain > 0 for gain in actual)/sum(gain > 0 for gain in labels.values()),
            f"judged_positions@{k}": sum(i in labels for i in order[:k])/k,
            "top1_known_relevant": float(bool(actual and actual[0])),
            "returned_any": float(bool(order))}

def run(root):
    verify(root)
    en = queries(root / "eng.tsv")
    zh = queries(root / "zho.tsv")
    labels = judgments(root / "qrels.gains.txt")
    ids = set().union(*(q.keys() for q in labels.values()))
    native = corpus(root / "csl.jsonl.gz", ids)
    translated = corpus(root / "csl.gt.063023.jsonl.gz", ids)
    # Keep the published audit on its original tokenization even if the CLI
    # gains new search profiles.
    engine = Engine((Document(i, *native[i], " ".join(translated[i])) for i in sorted(ids)),
                    tokenizer="legacy")
    rows = {}
    for mode in (*MODES, "native_human_query_translation"):
        current = {}
        for topic in TOPICS:
            query, channel = (zh[topic], "native") if mode == "native_human_query_translation" else (en[topic], mode)
            ranked = engine.search(query, channel, 10)
            current[str(topic)] = measurements([d["id"] for d in ranked], labels[topic])
        rows[mode] = current
    return {
        "dataset": "NeuCLIRTech / CSL (selected-topic judged-document union only)",
        "tech_revision": TECH_REV, "csl_revision": CSL_REV,
        "topics": TOPICS,
        "pool_documents":len(ids),
        "topic_judgments":sum(map(len, labels.values())),
        "aggregate": {
            mode: {metric: statistics.mean(row[metric] for row in per_topic.values())
                   for metric in next(iter(per_topic.values()))}
            for mode,per_topic in rows.items()},
        "per_topic": rows}

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, help="Directory containing the five pinned public benchmark files")
    args = p.parse_args(argv)
    try:
        print(json.dumps(run(args.data), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        print(f"evaluate: {exc}", file=sys.stderr)
        return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
