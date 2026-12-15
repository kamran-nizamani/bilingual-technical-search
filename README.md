# Chinese–English Technical Search

An offline browser workspace and command-line tool for searching technical collections in Chinese or English. Index Chinese titles and abstracts with character bigrams, optionally index pretranslated English text in a second BM25 index, and inspect the retrieval terms behind each match. No account, service, API key, model, or installation is needed for the app. Python 3.11+; verified on Python 3.12.16.

## Browser workspace

From this directory, run `python web_app.py` (Windows: `py web_app.py`),
then open **http://127.0.0.1:8000/**. If that port is busy, run
`python web_app.py --port 8001` and use the address shown in the terminal.
Keep the terminal open while searching; press Ctrl+C when finished.
There are no runtime packages to install beyond Python 3.11+.

1. Choose your own UTF-8 JSONL file, with one record per line (see schema
   below). You can also select `demo.jsonl` explicitly.
2. Enter a query and choose **Original**, **English**, or **Hybrid**.
3. Inspect each result's matched terms, channel and rank, original text,
   and supplied English where present.

Example input (one line, UTF-8 without a byte-order mark):

```json
{"id":"n1","title":"索引结构","text":"倒排索引结构","english":"inverted index structure"}
```

Search `索引` in Original mode, or `inverted index` in English mode. A
valid corpus with no lexical matches is not an error. English mode
explicitly says when no usable English was indexed; Hybrid still checks
the original index. Invalid rows show a line number when available. The browser
and CLI both reject rows with repeated field names or invalid Unicode escapes;
the parser does not silently choose one of two conflicting values.
The same Python engine serves both interfaces. Terms are normalized
lexical evidence, not source-position highlights or generated translations.

The workspace listens only on loopback. Files travel between your browser
and the Python process on the same machine; the server rebuilds the
in-memory indexes for each search and does not log searches, store files,
or request anything externally. Corpus size is capped at 512 KiB and
2,500 records; body fields at 12,000 characters, IDs at 200 characters,
titles at 500, queries at 300, and results at 20. This is not a shared
server, production-hosted app, automatic translator, or service for very
large datasets.

### Validation

```sh
python -m unittest discover -v
```

These tests include the CLI, original scoring/evaluation tests, and live
loopback HTTP tests for result evidence, invalid input, mode coverage,
file limits, and request origin. To run the optional Chromium acceptance
check in an isolated environment:

```sh
python -m pip install playwright
python -m playwright install chromium
python tests/check_browser.py
```

Set `CHROMIUM_PATH` to an existing Chromium executable to avoid the browser
download. The script creates its own corpus, uses the actual file input,
and checks desktop and 360 px layouts. It does not access remote services.

## Command-line usage

Clone this repository, open a terminal in its directory, then run:

    python -m unittest -v
    python techsearch.py demo.jsonl "duplicate delivery" --mode translation -k 3
    python techsearch.py demo.jsonl "数据库索引" --mode native -k 3
    python techsearch.py demo.jsonl "GPU 张量 memory" --mode hybrid -k 3
    python techsearch.py demo.jsonl "volcanic ash sedimentation"

The first query returns **queue**; the second **index**; the third **gpu**, with evidence from both channels; the fourth returns **no_lexical_match**. If your terminal cannot display Chinese, select UTF-8 (on Windows, PowerShell: `$env:PYTHONUTF8 = "1"` before starting Python). Exit 2 means invalid input or corpus; no match is valid and exits 0.

Use one UTF-8 JSON object per line. Required keys are unique nonblank string `id`, `title`, and `text`; optional `english` holds a pretranslated title and abstract. A corpus can contain untranslated documents, which remain searchable in the native channel. The app does not translate input or call a model. Use original-language terms with `native`, English with `translation` when available, or mixed-language terms with `hybrid`. The local demo corpus is authored for this package and is not used in the real-data audit.

## Design

```text
UTF-8 JSONL ──► Native title + text ──► Han bigrams / Latin tokens ──► BM25
           └──► Optional translated text ─► Same normalization ──► BM25
                                           rank fusion / chosen channel
                                                        │
                              JSON result, original title, normalized term evidence
```

Both indexes are memory-resident and built for each CLI invocation. NFKC normalization + casefold handle common full-width forms; Han bigrams avoid requiring pre-spaced Chinese. Basic Latin technical tokens and a small fixed English stop list are used. BM25 uses `k1=1.2` and `b=0.75`; reciprocal-rank fusion combines the first 50 ranks per channel (more only if you ask for over 50 results), with constant 60. Matches report the actual normalized term or bigram in the indexed channel; these are lexical evidence, not a claim about meaning or translation quality. Equal scores break ties by document ID. No overlap means no result, not proof that no relevant document exists.

## Reproduce the public-data audit

These commands are optional. The first requires internet and around 235 MB of free space; the second reads the data locally.

    python fetch_data.py benchmark-data
    python evaluate.py benchmark-data > rerun.json

The downloader pins both dataset revisions and verifies five SHA-256 digests. No benchmark inputs or licensed corpus content are bundled. Retain source attribution if you use the external data. See [NeuCLIRTech](https://arxiv.org/abs/2602.05334), [official benchmark data and terms](https://huggingface.co/datasets/neuclir/tech) (CC BY 4.0), and [CSL document data and terms](https://huggingface.co/datasets/neuclir/csl) (listed as Apache 2.0).

The audit used the same fixed pool of 6,262 unique documents judged for at least one of 17 selected computing topics (7,560 topic–document judgments). The query IDs were selected by subject before scores were run; no data was used to tune variants. Ground-truth gains are 0/1/3. For a given topic, an unjudged result contributes zero measured gain, not a confirmed negative. All reported values are topic means. Known recall uses the set of officially positive documents in the selected pool. Judged positions is the fraction of ten result slots with judgments.

| Input and search channel | nDCG@10 | Known recall@10 | Judged positions@10 | Known relevant at rank 1 |
| --- | ---: | ---: | ---: | ---: |
| English query → original Chinese documents | 0.083 | 0.035 | 0.429 | 4/17 |
| English query → pretranslated English documents | 0.144 | 0.061 | 0.859 | 3/17 |
| English query → both channels, rank fusion | 0.149 | 0.057 | 0.729 | 4/17 |
| Dataset-supplied human Chinese query → original Chinese documents | 0.378 | 0.219 | 0.888 | 11/17 |

Translation materially increased measured judged-pool nDCG relative to raw English matching. Fusion barely improved nDCG and reduced known recall and judged-position coverage compared with translated-document BM25; this audit does **not** establish it as a clear improvement. I would start with `translation` for English-only queries when reliable translations are already available, and use `native` for Chinese queries. The human Chinese query result is a reference condition, not functionality that turns English into Chinese on demand. All 17 answerable queries returned something in the four settings; this does not measure false accepts. The only no-match validation is the separate synthetic demo.

The pool was constructed from judgments, not a random sample or blind search over the original collection. These numbers are not full-corpus benchmark scores, not directly comparable to the dataset's published nDCG@20, and not evidence of production relevance. This MVP does not include embeddings, machine translation, indexing/extraction PDF workflow, authenticated web deploy, or scalability guarantees. Next evaluation: a predetermined held-out topic sample over the entire corpus, shared tokenization against a multilingual embedding/reranker baseline, and manually judged unknowns for abstention.

## Reference scorer validation (separate from the pooled audit)

The project's graded nDCG calculation uses the benchmark's already-assigned
gains (0, 1, 3) directly. A regression test checks that ranking gains [1, 3]
at cutoff 2 yields 0.79670758, which would change if the gains were exponentiated.

To test the same implementation against NIST's reference scorer, replay two
published NeuCLIRTech CLIR ranking files. This scores the authors' rankings
across all 110 topics without running their retrieval models. It does not
replace the 17-topic judged-pool audit above and the metrics are not comparable.

| Published ranking | Card nDCG@20 | NIST nDCG@20 | Project nDCG@20 |
| --- | ---: | ---: | ---: |
| Document translation + BM25 | .237 | .2374 | .2373503353 |
| Multilingual E5 Large Instruct | .151 | .1510 | .1510372287 |

All 220 topic-level comparisons agree to the four-decimal precision emitted by
`trec_eval`. See `reference-replay.json` for measured differences. No ranker
or model weights were added.

Re-run from this directory with Python 3.11+, curl, git, make and a C compiler.
The inputs remain with their original publishers; the package contains no
official rankings or judgment files.

```bash
set -e
mkdir -p reference-inputs
base=https://huggingface.co/datasets/neuclir/tech/resolve/13ed3bb9b7b4570148026c286bed7490594d944a
for path in data/qrels.gains.txt runs/bm25dt_clir.trec runs/me5large_clir.trec; do
    curl -fL "$base/$path" -o "reference-inputs/${path##*/}"
done
git clone --branch v9.0.8 --depth 1 https://github.com/usnistgov/trec_eval.git reference-trec-eval
test "$(git -C reference-trec-eval rev-parse HEAD)" = d95ca64e14a47d763ae349fb65e6d8cde4141dbd
make -C reference-trec-eval
python3 replay_reference.py reference-inputs --trec-eval reference-trec-eval/trec_eval
python3 -m unittest -q
```

Sources: [NeuCLIRTech dataset card](https://huggingface.co/datasets/neuclir/tech/blob/13ed3bb9b7b4570148026c286bed7490594d944a/README.md)
and [NIST trec_eval v9.0.8](https://github.com/usnistgov/trec_eval/tree/d95ca64e14a47d763ae349fb65e6d8cde4141dbd).
