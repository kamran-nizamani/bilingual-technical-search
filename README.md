# Chinese–English Technical Search

An offline command-line MVP for searching technical collections in Chinese or English. Index Chinese titles and abstracts with character bigrams, optionally index pretranslated English text in a second BM25 index, and inspect the retrieval terms behind each match. No account, service, API key, model, or installation is needed for the demo. Python 3.11+; verified on Python 3.12.16.

## Run

Clone this repository, open a terminal in its directory, then run:

    python -m unittest -v
    python techsearch.py demo.jsonl "duplicate delivery" --mode translation -k 3
    python techsearch.py demo.jsonl "数据库索引" --mode native -k 3
    python techsearch.py demo.jsonl "GPU 张量 memory" --mode hybrid -k 3
    python techsearch.py demo.jsonl "volcanic ash sedimentation"

The first query returns **queue**; the second **index**; the third **gpu**, with evidence from both channels; the fourth returns **no_lexical_match**. If your terminal cannot display Chinese, select UTF-8 (on Windows, PowerShell: `$env:PYTHONUTF8 = "1"` before starting Python). Exit 2 means invalid input or corpus; no match is valid and exits 0.

Use one UTF-8 JSON object per line. Required keys are unique nonblank string `id`, `title`, and `text`; optional `english` holds a pretranslated title and abstract. Duplicate JSON field names or duplicate document IDs are rejected instead of silently replacing earlier content. All decoded text fields must also contain valid Unicode: even in a UTF-8 JSONL file, an escaped unpaired surrogate is rejected with the line and field name (exit 2), before ranking. Valid supplementary characters are accepted whether escaped as a pair or written literally. The direct `Engine` constructor uses the same document-field validation and rejects an empty corpus; duplicate IDs, blank required fields and invalid Unicode cannot silently enter its index. Its search method rejects malformed or blank queries, invalid modes and result counts other than integers from 1 to 100 (including booleans), and explicitly requested translation-only search when the corpus has no usable translated tokens. A valid query that matches no indexed term still returns an empty result, and hybrid search can use untranslated documents through the native channel. The CLI rejects malformed query arguments (including surrogate-escaped POSIX bytes) before indexing or emitting JSON, for either tokenizer. Literal replacement characters and valid supplementary Unicode remain valid inputs. The CLI emits readable Unicode JSON when the output stream supports it; restricted output codecs (such as ASCII or Windows-1252) automatically use JSON Unicode escapes instead of failing or losing evidence, even with non-strict stream error handling. Decoded queries, titles and matches are identical. A corpus can contain untranslated documents, which remain searchable in the native channel. The app does not translate input or call a model. Use original-language terms with `native`, English with `translation` when available, or mixed-language terms with `hybrid`. The local demo corpus is authored for this package and is not used in the real-data audit.

Malformed UTF-8 and JSON records that exceed the decoder's nesting limit are rejected with the corpus path and line number; the CLI exits 2 without a partial search report. The corpus schema remains flat. LF, CRLF and CR line endings are supported.

## Design

```text
UTF-8 JSONL ──► Native title + text ──► Han bigrams / Latin tokens ──► BM25
           └──► Optional translated text ─► Same normalization ──► BM25
                                           rank fusion / chosen channel
                                                        │
                              JSON result, original title, literal term evidence
```

Both indexes are memory-resident and built for each CLI invocation. NFKC normalization + casefold handle common full-width forms; Han bigrams avoid requiring pre-spaced Chinese. Basic Latin technical tokens and a small fixed English stop list are used. BM25 uses `k1=1.2` and `b=0.75`; reciprocal-rank fusion combines the first 50 ranks per channel (more only if you ask for over 50 results), with constant 60. Matches report the actual normalized term or bigram in the indexed channel; these are lexical evidence, not a claim about meaning or translation quality. Equal scores break ties by document ID. No overlap means no result, not proof that no relevant document exists.

## Symbol-aware technical terms (opt-in)

Use `--tokenizer technical` when a collection distinguishes C, C++, C#, and F#. The legacy tokenizer conflates C++ and C# into C (and F# into F). The opt-in lexer preserves these symbol-bearing language names, including normalized full-width forms, in both indexes and query evidence. A preceding compound separated by a hyphen, dot or plus (such as `modern-C++` or `interop.C#`) does not consume the language symbol; embedded identifier fragments such as `foo_c++` and longer names such as `C++ish` are not treated as exact language terms. Attached numeric versions such as C++17 emit both the exact version and C++ (not a bare 17), so an unversioned search can still find versioned documents. A version query may also retrieve general language records; this is lexical ranking, not exact version filtering. The opt-in technical tokenizer also recognizes assigned [Unicode 17.0 Unified_Ideograph ranges](https://www.unicode.org/Public/17.0.0/ucd/PropList.txt), including newer supplementary Han ideographs and the selected compatibility ideographs that survive NFKC. Unassigned gaps are separators rather than tokens. Han bigram construction stays the same; normalization still uses the Python runtime Unicode database. This is not full segmentation or a Unicode-version-independent normalization guarantee. The legacy regex and evaluation protocol are unchanged.

For example, on a corpus that contains those language names:

    python techsearch.py corpus.jsonl "C#" --mode hybrid --tokenizer technical

The output records the selected tokenizer. Default `legacy` preserves the original tokenization and the published 17-topic audit protocol. The new profile has synthetic regression coverage only; no benchmark scores were recomputed and no retrieval-quality improvement on external data is claimed.

### Matched symbol stress diagnostic (synthetic, separate from the public-data audit)

Reproduce the fixed comparison with `python symbol_stress.py > symbol-stress-results.json`.
The command runs the existing local search CLI for both profiles against the same
temporary UTF-8 corpus, and emits each query, the three ranked document IDs,
target evidence terms and aggregate counts. No new corpus, model or network
request is needed.

The diagnostic uses 15 deliberately balanced invented documents: five language
spellings (C, C++, C#, F, F#) crossed with three topics (exception handling,
memory allocation, data parsing). For each target, a Chinese-framed and an
English-framed query retain the exact language token (30 query forms per
mode/profile, not 30 independent human judgments). Within a topic, all texts
differ only by language name, and document IDs rotate across topics to make tie
breaking visible. The design was fixed before running the comparison; BM25
and fusion settings, document text and k=3 remain identical. The target is
defined by topic AND language; a different topic in the same language is not
an exact match.

| Mode | Profile | Exact target top 1 /30 | MRR@3 | Wrong-language top 1 /30 | Wrong-language slots /90 | Exact symbol in target evidence /30 |
|---|---|---:|---:|---:|---:|---:|
| Hybrid | Legacy | 11 | 0.600000 | 18 | 57 | 12 |
| Hybrid | Technical | 30 | 1.000000 | 0 | 30 | 30 |
| Native | Legacy | 12 | 0.666667 | 18 | 60 | 12 |
| Native | Technical | 30 | 1.000000 | 0 | 60 | 30 |
| Translation | Legacy | 8 | 0.455556 | 18 | 57 | 8 |
| Translation | Technical | 20 | 0.805556 | 0 | 30 | 30 |

All conditions returned 90 result slots, so a lower wrong-language count
is not explained by an empty result list. In hybrid mode the exact target
moves to first place for all 30 templates, but 30 wrong-language suggestions
remain in the 90 returned positions. Native wrong-language slots do not
improve at all (60/90) despite improved top-1. Translation alone still ranks
a wrong topic first for 10 queries, even though it chooses the correct language.
The six plain topic queries (without a symbol) per mode have identical ranked
IDs across profiles (18/18 paired controls). Exact symbol evidence means the
target appears within k=3 and its matched terms include the normalized symbol.

This is a controlled synthetic lexical diagnostic, not a relevance benchmark,
human-validated language test, general guarantee or statistical significance
claim. The templates intentionally favor isolating one lexical difference.
The results do not measure external retrieval quality; neither tokenizer
nor the earlier public-data audit was changed for this experiment. A future
held-out task needs independently authored and checked natural queries and
non-template document distractors.

Related work: [Zeng et al., Code-Switching Information Retrieval (Findings of
ACL 2026)](https://aclanthology.org/2026.findings-acl.636/) already evaluates
mixed-language retrieval including code search, and its rewriting instructions
preserve program tokens. The narrower question here is the effect of this
particular symbol-aware lexical profile on controlled rank confusions, not
novelty of code-switching or retaining code tokens.

## Reproduce the public-data audit

These commands are optional. The first requires internet and around 235 MB of free space; the second reads the data locally.

    python fetch_data.py benchmark-data
    python evaluate.py benchmark-data > rerun.json

The downloader pins both dataset revisions and verifies five SHA-256 digests. Verified files are installed atomically without replacing an existing destination, even if it appears during download. Existing inputs must be regular files, not symlinks or special files; files that change identity or observed revision during verification are rejected. This is intended for a trusted local download directory, not an adversarial filesystem sandbox. Use a local filesystem that supports hard links; on unsupported filesystems the downloader fails without replacing data. No benchmark inputs or licensed corpus content are bundled. Retain source attribution if you use the external data. See [NeuCLIRTech](https://arxiv.org/abs/2602.05334), [official benchmark data and terms](https://huggingface.co/datasets/neuclir/tech) (CC BY 4.0), and [CSL document data and terms](https://huggingface.co/datasets/neuclir/csl) (listed as Apache 2.0).

The audit used the same fixed pool of 6,262 unique documents judged for at least one of 17 selected computing topics (7,560 topic–document judgments). The query IDs were selected by subject before scores were run; no data was used to tune variants. Ground-truth gains are 0/1/3. For a given topic, an unjudged result contributes zero measured gain, not a confirmed negative. All reported values are topic means. Known recall uses the set of officially positive documents in the selected pool. Judged positions is the fraction of ten result slots with judgments.

| Input and search channel | nDCG@10 | Known recall@10 | Judged positions@10 | Known relevant at rank 1 |
| --- | ---: | ---: | ---: | ---: |
| English query → original Chinese documents | 0.083 | 0.035 | 0.429 | 4/17 |
| English query → pretranslated English documents | 0.144 | 0.061 | 0.859 | 3/17 |
| English query → both channels, rank fusion | 0.149 | 0.057 | 0.729 | 4/17 |
| Dataset-supplied human Chinese query → original Chinese documents | 0.378 | 0.219 | 0.888 | 11/17 |

Translation materially increased measured judged-pool nDCG relative to raw English matching. Fusion barely improved nDCG and reduced known recall and judged-position coverage compared with translated-document BM25; this audit does **not** establish it as a clear improvement. I would start with `translation` for English-only queries when reliable translations are already available, and use `native` for Chinese queries. The human Chinese query result is a reference condition, not functionality that turns English into Chinese on demand. All 17 answerable queries returned something in the four settings; this does not measure false accepts. The only no-match validation is the separate synthetic demo.

The pool was constructed from judgments, not a random sample or blind search over the original collection. These numbers are not full-corpus benchmark scores, not directly comparable to the dataset's published nDCG@20, and not evidence of production relevance. This MVP does not include embeddings, machine translation, indexing/extraction PDF workflow, UI, authenticated web deploy, or scalability guarantees. Next evaluation: a predetermined held-out topic sample over the entire corpus, shared tokenization against a multilingual embedding/reranker baseline, and manually judged unknowns for abstention.

## Reference scorer validation (separate from the pooled audit)

The project's graded nDCG calculation uses the benchmark's already-assigned
gains (0, 1, 3) directly. A regression test checks that ranking gains [1, 3]
at cutoff 2 yields 0.79670758, which would change if the gains were exponentiated. The scorer rejects duplicate ranked document IDs (including beyond the cutoff), unsupported gains, and nonpositive cutoffs rather than reporting inflated metrics. Direct calls to `measurements` label metrics with the requested cutoff; the pooled audit continues to use 10.

To test the same implementation against NIST's reference scorer, replay two
published NeuCLIRTech CLIR ranking files. This scores the authors' rankings
across all 110 topics without running their retrieval models. It does not
replace the 17-topic judged-pool audit above and the metrics are not comparable.

| Published ranking | Card nDCG@20 | NIST nDCG@20 | Project nDCG@20 |
| --- | ---: | ---: | ---: |
| Document translation + BM25 | .237 | .2374 | .2373503353 |
| Multilingual E5 Large Instruct | .151 | .1510 | .1510372287 |

The replay rejects non-finite or out-of-range reference scores (including the aggregate) before checking the tolerance. Each reference-scorer invocation has a 120-second timeout; a failed or stalled invocation exits 2 with a diagnostic on stderr and no report on stdout. Missing input files or malformed reference results also exit 2. All 220 topic-level comparisons agree to the four-decimal precision emitted by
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
