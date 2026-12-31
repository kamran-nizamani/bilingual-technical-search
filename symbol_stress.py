"""Reproducible matched synthetic symbol stress comparison through the search CLI."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

SYMBOLS = ("C", "C++", "C#", "F", "F#")
TOPICS = (("异常处理", "exception handling"), ("内存分配", "memory allocation"), ("数据解析", "data parsing"))
PROFILES = ("legacy", "technical")
MODES = ("hybrid", "native", "translation")
K = 3
HERE = Path(__file__).resolve().parent


def design():
    """Construct fixed, balanced inputs and labels; no external corpus or annotations."""
    documents, queries, controls, labels = [], [], [], {}
    for t, (zh, en) in enumerate(TOPICS):
        for j, symbol in enumerate(SYMBOLS):
            doc_id = f"t{t}-d{(j+t)%5}"
            labels[doc_id] = {"topic": t, "symbol": symbol}
            documents.append({"id": doc_id, "title": f"{symbol} {zh}",
                              "text": f"{zh} {en}", "english": f"{symbol} {en}"})
            for form, phrase in (("zh", zh), ("en", en)):
                queries.append({"query": f"{symbol} {phrase}", "form": form,
                                "topic": t, "symbol": symbol, "target": doc_id})
        for form, phrase in (("zh", zh), ("en", en)):
            controls.append({"query": phrase, "form": form, "topic": t})
    return documents, queries, controls, labels


def rank_cli(corpus, query, mode, profile):
    result = subprocess.run([sys.executable, "-X", "utf8", str(HERE / "techsearch.py"), str(corpus), query,
                             "--mode", mode, "--tokenizer", profile, "-k", str(K)],
                            capture_output=True, check=True, encoding="utf-8", timeout=10)
    response = json.loads(result.stdout)
    if (response["query"], response["mode"], response["tokenizer"]) != (query, mode, profile):
        raise ValueError("Unexpected search response")
    return response["results"]


def score_row(row, labels):
    ids = row["ranked_ids"]
    target = row["target"]
    relevant_rank = ids.index(target) + 1 if target in ids else None
    wrong_language = [labels[doc_id]["symbol"] != row["symbol"] for doc_id in ids]
    return {
        "target_top1": int(relevant_rank == 1),
        "reciprocal_rank": 1 / relevant_rank if relevant_rank else 0,
        "wrong_language_top1": int(bool(wrong_language and wrong_language[0])),
        "wrong_language_slots": sum(wrong_language),
        "returned_slots": len(ids),
        "exact_symbol_target_evidence": int(row["symbol"].casefold() in row["target_matches"]),
    }


def summarize(rows, labels):
    scores = [score_row(row, labels) for row in rows]
    totals = {key: sum(score[key] for score in scores) for key in scores[0]}
    totals["mrr_at_3"] = round(totals.pop("reciprocal_rank") / len(rows), 6)
    return {"queries": len(rows), **totals, "possible_slots": K * len(rows)}


def run():
    documents, queries, controls, labels = design()
    rows, control_rows, summaries = [], [], []
    with tempfile.TemporaryDirectory() as directory:
        corpus = Path(directory) / "symbols.jsonl"
        corpus.write_text("".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in documents),
                          encoding="utf-8")
        for mode in MODES:
            for profile in PROFILES:
                group = []
                for query in queries:
                    results = rank_cli(corpus, query["query"], mode, profile)
                    target = next((r for r in results if r["id"] == query["target"]), None)
                    matches = sorted({term for hit in target["evidence"].values() for term in hit["matches"]}) if target else []
                    row = {**query, "mode": mode, "profile": profile,
                           "ranked_ids": [r["id"] for r in results], "target_matches": matches}
                    group.append(row)
                rows.extend(group)
                summaries.append({"mode": mode, "profile": profile, **summarize(group, labels)})
                for control in controls:
                    results = rank_cli(corpus, control["query"], mode, profile)
                    control_rows.append({**control, "mode": mode, "profile": profile,
                                         "ranked_ids": [r["id"] for r in results]})
    equivalence = []
    for mode in MODES:
        ranks = {(r["topic"], r["form"], r["profile"]): r["ranked_ids"]
                 for r in control_rows if r["mode"] == mode}
        same = sum(ranks[c["topic"], c["form"], "legacy"] == ranks[c["topic"], c["form"], "technical"]
                   for c in controls)
        equivalence.append({"mode": mode, "same_ranking": same, "controls": len(controls)})
    return {"study": "synthetic_matched_symbol_stress", "k": K, "documents": documents,
            "summary": summaries, "control_equivalence": equivalence,
            "rows": rows, "control_rows": control_rows}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False))
