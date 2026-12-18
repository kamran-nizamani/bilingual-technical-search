"""Offline BM25 practice over three fictional notes. Python 3, no packages needed."""
import argparse
from collections import Counter, defaultdict
from math import log1p
import re

NOTES = (
    "Python mein CSV file read karo",
    "Python mein website banao",
    "Excel se CSV export karo",
)


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold())


class SearchIndex:
    def __init__(self, notes=NOTES):
        self.notes = tuple(notes)
        self.postings = defaultdict(dict)
        self.lengths = []
        for note_id, note in enumerate(self.notes):
            terms = tokens(note)
            self.lengths.append(len(terms))
            for term, frequency in Counter(terms).items():
                self.postings[term][note_id] = frequency
        self.average = sum(self.lengths) / max(1, len(self.notes))

    def search(self, query):
        contributions = defaultdict(dict)
        k1, b = 1.2, 0.75
        for term in dict.fromkeys(tokens(query)):
            matches = self.postings.get(term)
            if not matches:
                continue
            n, df = len(self.notes), len(matches)
            idf = log1p((n - df + 0.5) / (df + 0.5))
            for note_id, tf in matches.items():
                length_factor = 1 - b + b * self.lengths[note_id] / self.average
                contributions[note_id][term] = idf * tf * (k1 + 1) / (tf + k1 * length_factor)
        ranked = [(i + 1, self.notes[i], sum(parts.values()), parts)
                  for i, parts in contributions.items()]
        return sorted(ranked, key=lambda hit: (-hit[2], hit[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    query = parser.parse_args().query
    index = SearchIndex()
    for term in dict.fromkeys(tokens(query)):
        ids = ", ".join(str(i + 1) for i in index.postings.get(term, {}))
        print(f"Index: {term} -> {ids or 'no notes'}")
    results = index.search(query)
    if not results:
        print("No matching notes.")
        return
    for rank, (note_id, note, score, parts) in enumerate(results, 1):
        why = ", ".join(f"{term} +{part:.3f}" for term, part in parts.items())
        print(f"{rank}. Note {note_id}: {note} | {score:.3f} ({why})")


if __name__ == "__main__":
    main()
