# Failure Diagnosis and Improvement in Multi-hop RAG

Research mini-project for the DATA-UX Lab, Kongju National University. It measures why a basic RAG pipeline fails on
[MultiHop-RAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG) (COLM 2024), separates retrieval failures from
generation failures with controlled evidence swaps, and tests an improvement designed from that diagnosis.

**[Report (PDF, 6 pages)](report/report.pdf)** · [Failure cases in full](report/failure_cases.md) ·
[Question-level results (CSV)](results/eval/question_level_results.csv)

## Results

Accuracy in percent on 240 held-out questions, 60 per type:

| Condition | All | Inference | Comparison | Temporal | Null | Recall@6 | Completeness@6 |
|---|---|---|---|---|---|---|---|
| Baseline | 38.8 | 73.3 | 26.7 | 16.7 | 38.3 | 42.7 | 17.2 |
| Oracle evidence | 47.2\* | 86.7 | 33.3 | 21.7 | n/a | 100.0 | 100.0 |
| Decomposition only | 41.7 | 73.3 | 28.3 | 23.3 | 41.7 | 54.7 | 29.4 |
| Evidence check only | 62.5 | 80.0 | 51.7 | 35.0 | 83.3 | 42.7 | 17.2 |
| Publisher indexed† | 40.0 | 80.0 | 28.3 | 16.7 | 35.0 | 43.7 | 18.9 |
| Publisher indexed + evidence check† | 65.8 | 88.3 | 53.3 | 38.3 | 83.3 | 43.7 | 18.9 |
| **Improved (both)** | 63.8 | 88.3 | 65.0 | 33.3 | 68.3 | 54.7 | 29.4 |

† Control added after the main evaluation, to check that the baseline was not too weak.

\* 180 answerable questions only; on these the baseline scores 38.9 and the improved system 62.2.

- **Diagnosis:** exactly the right evidence repairs only 24 of the 110 wrong answers to answerable questions. Using
  evidence was a bigger problem than finding it. In 62 of the 86 generation failures the model reaches no
  conclusion at all: it refuses or gives neither Yes nor No, even with complete evidence.
- **Improvement:** +25.0 points over the baseline (95% CI +17.9 to +32.1, exact McNemar p < 0.001). Almost all of it comes
  from the evidence-check prompt. Part of it is answer form: if all 26 baseline answers that are neither Yes nor No
  were counted as correct, the lead would be +14.2 points (p < 0.001).
- **What did not work:** decomposed retrieval finds more evidence but adds no significant accuracy, and it makes the
  model answer more unanswerable questions. The evidence check with one LLM call does as well overall. The temporal gain is no better than guessing: 20 of 46 verdicts are right.

## Setup

Requires an Apple Silicon Mac (generation uses MLX), [uv](https://docs.astral.sh/uv/), about 20 GB of free disk and
8 GB of free memory. The versions used are pinned in `uv.lock`.

```bash
uv sync
uv run python src/prepare_data.py
```

The generator is `mistralai/Mistral-7B-Instruct-v0.3`, quantized locally to 4 bits (download about 14.5 GB,
which can be deleted afterwards):

```bash
uv run hf download mistralai/Mistral-7B-Instruct-v0.3 --revision 0d4b76e1efeb5eb6f6b5e757c79870472e04bd3a \
  --include "model-*.safetensors" --include "*.json" --local-dir models/mistral-original
uv run python scripts/quantize_model.py models/mistral-original models/mistral-7b-instruct-v0.3-4bit
```

## Reproduce

To check the reported numbers from the stored answers, without the model:

```bash
uv run python src/analyze.py --split dev
uv run python src/analyze.py --split eval
uv run python report/build_report.py
uv run pytest
```

To generate every answer again, first move the stored ones away. Runs resume from saved questions, so with the stored
answers in place there is nothing left to run.

```bash
mv results results_stored
uv run python src/run_experiment.py --split dev --conditions baseline oracle gold_in_context improved \
  oracle_evidence_check no_context
uv run python src/run_experiment.py --split dev --conditions baseline --top-k 4
uv run python src/run_experiment.py --split dev --conditions baseline --top-k 10
uv run python src/compare_retrievers.py
uv run python src/run_experiment.py --split eval
uv run python src/count_tokens.py
uv run python src/analyze.py --split dev
uv run python src/analyze.py --split eval
uv run python report/build_report.py
uv run pytest
```

One full pass over the evaluation set takes several hours on an M3 Pro.

## Experimental conditions

| Condition | Context given to the LLM | Prompt |
|---|---|---|
| `no_context` | none | baseline |
| `baseline` | BM25 top 6 | baseline |
| `oracle` | gold evidence sentences only | baseline |
| `gold_in_context` | BM25 top 6, missing gold chunks swapped in for the lowest-ranked distractors | baseline |
| `decomposition_only` | decomposed, publisher-filtered retrieval, top 6 | baseline |
| `evidence_check_only` | BM25 top 6 | evidence check |
| `improved` | decomposed, publisher-filtered retrieval, top 6 | evidence check |
| `oracle_evidence_check` | gold evidence sentences only | evidence check |
| `gold_removed` | BM25 top 6 after deleting every gold chunk | baseline |
| `gold_removed_evidence_check` | same as above | evidence check |
| `source_indexed` | BM25 top 6, publisher name indexed with each passage | baseline |
| `source_indexed_evidence_check` | same as above | evidence check |

The gold answer is never shown to the model.

## Main settings

All settings are in [`config.json`](config.json) and all prompts in [`src/prompts.py`](src/prompts.py).

| Setting | Value |
|---|---|
| Questions | 120 development (30 per type), 240 evaluation (60 per type), no shared evidence sentences |
| Shared articles | 23 of the 202 evaluation evidence articles also appear in development |
| Yes/no balance | 50% Yes, 50% No in comparison and temporal questions |
| Chunking | whole sentences, up to 180 words, 2-sentence overlap |
| Baseline retriever | BM25, top 6 |
| Generator | Mistral-7B-Instruct-v0.3, 4-bit, greedy decoding |
| Seed | 42 |

## Layout

```
config.json               experiment settings
data/dev.json, eval.json  selected questions with gold evidence
src/prepare_data.py       download, chunking, sampling
src/retrieval.py          BM25, dense and hybrid retrieval
src/decomposition.py      query decomposition and publisher filter
src/run_experiment.py     runs the conditions
src/metrics.py            scoring rules
src/count_tokens.py       prompt and output tokens per question
src/analyze.py            metrics, paired tests, failure attribution
results/                  question-level outputs and summaries
report/                   report source and PDF
```

## Data licence

The questions and evidence in `data/` and `results/` come from MultiHop-RAG (Tang and Yang, COLM 2024), released under
ODC-BY.

## Use of AI tools

Claude Code (Anthropic) was used throughout this project: to help design the experiments, write and debug the code, run
the experiments, analyse the failures, and draft the README and report. All reported numbers come from the
experiment outputs stored in `results/`.
