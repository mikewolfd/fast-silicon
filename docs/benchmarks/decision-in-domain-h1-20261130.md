# In-domain decision loader and evaluation runner

`scripts/evaluate_decision_rows.py` reads decision JSONL from the file named by `FAST_SILICON_DECISION_ROWS`. Each row has a unique `id`, a `source_id`, a `task`, and a `label_source` of `human` or `inferred`. Keep the input file and captured scores outside the repository. Only human decisions enter the fit and test sets. Use the same `source_id` for all rows from one document.

| `task` | Additional decision fields | Optional score fields, with `id` |
| --- | --- | --- |
| `groundedness` | `context`, `output`, boolean `is_faithful` | `p_yes` in [0, 1] |
| `preference` | `prompt`, two to four `candidates`, zero-based `gold_idx` | One `scores` entry per candidate, in input order |
| `routing` | `text`, `label` from the label list or `none` | `scores` mapping each label to its score |

Supply the label list with `--labels` as a JSON object mapping each label to a one-line description. Omit `--scores` to validate rows and print the split. With `--scores`, the runner joins by ID, fits a profile using only the fit rows (converting groundedness `p_yes` into log-odds units matching `GenRMScorer`), optionally applies conformal binomial error control (`--target-error`, `--delta`) or decoupled floor-only routing coverage (`--routing-coverage`), calculates its digest, and measures that rule on the held-out rows with document-clustered 95% bootstrap intervals (`source_id`) and optional per-subset warnings (`by_subset`). This replay uses a zero noise band because each item has one supplied score vector. The fit side gets the first half of documents in a stable hash order, rounded down for an odd document count.

The following uses exclusively the synthetic fixture in a project environment. Remove `--scores` to run the split check alone.

```sh
FAST_SILICON_DECISION_ROWS=tests/fixtures/decision_h1_rows.jsonl \
  uv run python scripts/evaluate_decision_rows.py \
  --labels tests/fixtures/decision_h1_labels.json \
  --scores tests/fixtures/decision_h1_scores.jsonl
```

On the base M5, both command forms returned the same split. One inferred row was excluded. Each split contains two different source documents, ten human rows, four groundedness items, two preference items, and four routing items.

| Split | Human rows | ID SHA-256 |
| --- | ---: | --- |
| Fit | 10 | `1ac1a1dacc1b6bee0962d31687b2ed120317dedfcd354f04c3fb1a4af187b8b8` |
| Test | 10 | `299564a62e2e14265b990d5c9899c90c9b5f194c32cffa391484126b8bd491ed` |

| Held-out task | Answered | Correct | Fit-rule SHA-256 |
| --- | ---: | ---: | --- |
| Groundedness | 4/4 | 4/4 | `8bb53774488c01c8235a3f186696f3cdc9ca0a03eb4620126069a1210150c736` |
| Preference | 2/2 | 2/2 | `5f4890c8a43ae1425b399f1f74231585bc4c7d1719c6d75f945131cce7b9b277` |
| Routing | 4/4 | 4/4 | `d6f1db73013f2acba0656e9b06e0d18acd0febd9eab007a70dddd2738700095f` |

These exact counts check the synthetic fixture. Owner-labelled evaluation, model-generated scores for that evaluation, and baseline comparisons require the owner data. The fixture tests verify that source documents stay on one side, changes to held-out scores leave the fit-rule digests unchanged, and invalid score joins and missing document IDs fail.

The M5 CPU comparison matched all 753 shared outcomes and added three passes. The four known failures retained their test names. This package used no model, download, or M5 GPU-lock hold.
