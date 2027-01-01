"""Score pinned published rankings; never compare them to pooled audit scores."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import subprocess
import sys

from evaluate import TECH_REV, SHA, ndcg_at_k

REFERENCE_TIMEOUT_SECONDS = 120

RUNS = {
    "bm25dt_clir.trec": ("a3dfd1eafd257ce1270a51f8185050d6b34dfffb17719751ba224a1ca3f7978d", "0.237"),
    "me5large_clir.trec": ("bd3026ec3ae02eb6f2e344079d08cb922c0ce27a8b6678bb10e0619eb4a2673d", "0.151"),
}


def require_digest(path, expected):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"{path.name}: checksum mismatch")


def load_labels(path):
    out = defaultdict(dict)
    with path.open(encoding="utf-8") as source:
        for line in source:
            topic, _, doc, gain_text = line.split()
            gain = int(gain_text)
            if gain not in (0, 1, 3) or doc in out[topic]:
                raise ValueError("unexpected gain or duplicate judgment")
            out[topic][doc] = gain
    if len(out) != 110 or sum(map(len, out.values())) != 35962:
        raise ValueError("unexpected topic or judgment count")
    return out


def load_rankings(path):
    out = defaultdict(dict)
    with path.open(encoding="utf-8") as source:
        for line in source:
            topic, _, doc, _, score_text, _ = line.split()
            score = struct.unpack("f", struct.pack("f", float(score_text)))[0]
            if not math.isfinite(score) or doc in out[topic]:
                raise ValueError("unexpected score or duplicate run document")
            out[topic][doc] = score
    if any(len(docs) != 1000 for docs in out.values()):
        raise ValueError("expected 1,000 run entries per topic")
    # trec_eval uses float32 scores and descending document IDs to break ties.
    return {topic: sorted(docs, key=lambda doc: (docs[doc], doc), reverse=True)
            for topic, docs in out.items()}


def replay(folder, executable):
    qrels = folder / "qrels.gains.txt"
    require_digest(qrels, SHA[qrels.name])
    labels = load_labels(qrels)
    rows = {}
    for name, (digest, published) in RUNS.items():
        file = folder / name
        require_digest(file, digest)
        ranking = load_rankings(file)
        if ranking.keys() != labels.keys():
            raise ValueError(f"{name}: topic set mismatch")
        try:
            reference = subprocess.run(
                [str(executable), "-q", "-c", "-m", "ndcg_cut.20", str(qrels), str(file)],
                check=True, capture_output=True, text=True,
                timeout=REFERENCE_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"{name}: reference scorer timed out after {REFERENCE_TIMEOUT_SECONDS}s") from exc
        except subprocess.CalledProcessError as exc:
            raise ValueError(f"{name}: reference scorer failed (exit {exc.returncode})") from exc
        except OSError as exc:
            raise ValueError(f"{name}: could not start reference scorer") from exc
        oracle = {}
        for line in reference.stdout.splitlines():
            family, topic, value = line.split()
            if family == "ndcg_cut_20":
                if topic in oracle:
                    raise ValueError(f"{name}: duplicate reference result")
                try:
                    score = float(value)
                except ValueError as exc:
                    raise ValueError(f"{name}: invalid reference score for {topic}") from exc
                # NaN bypasses the later tolerance checks, and an out-of-range
                # value close to a boundary could otherwise pass the tolerance.
                if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                    raise ValueError(f"{name}: invalid reference score for {topic}")
                oracle[topic] = score
        if set(oracle) != set(labels) | {"all"}:
            raise ValueError(f"{name}: incomplete reference score set")
        per_topic = {topic: ndcg_at_k(ranking[topic], gains, 20)
                     for topic, gains in labels.items()}
        error = max(abs(per_topic[topic] - oracle[topic]) for topic in labels)
        mean = statistics.fmean(per_topic.values())
        if error > 0.000050001 or abs(mean - oracle["all"]) > 0.000050001:
            raise ValueError(f"{name}: project scorer differs beyond oracle output precision")
        if f"{mean:.3f}" != published:
            raise ValueError(f"{name}: score does not reproduce dataset card")
        rows[name] = {"published_ndcg_at_20": float(published),
                      "trec_eval_ndcg_at_20": oracle["all"],
                      "project_ndcg_at_20": round(mean, 10),
                      "max_topic_abs_error_vs_rounded_trec_eval": round(error, 10)}
    return {"dataset_revision": TECH_REV, "n_topics": len(labels),
            "scope": "published full-collection rankings; no new retrieval run",
            "metrics": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--trec-eval", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = replay(args.inputs, args.trec_eval.resolve())
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    except (OSError, ValueError) as exc:
        print(f"replay_reference: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
