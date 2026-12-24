# Failure Diagnosis and Improvement in Multi-hop RAG

Research mini-project for the DATA-UX Lab, Kongju National University. It measures why a basic RAG pipeline fails on
[MultiHop-RAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG) (COLM 2024), separates retrieval failures from
generation failures with controlled evidence swaps, and tests an improvement designed from that diagnosis.

Status: the design is frozen and the evaluation run is in progress. The report and evaluation results will be added when
it finishes.

## Development findings

Accuracy on the 120 development questions, used to design the improvement and not as final results:

| Question type | Baseline | Oracle evidence | Improved |
|---|---|---|---|
| Inference | 0.80 | 0.97 | 0.83 |
| Comparison | 0.27 | 0.37 | 0.67 |
| Temporal | 0.13 | 0.17 | 0.53 |
| Null | 0.30 | n/a | 0.83 |

Correct evidence alone leaves most comparison and temporal failures in place, so the main bottleneck for this generator
is deciding from evidence rather than finding it.

## Setup

Requires an Apple Silicon Mac (generation uses MLX), [uv](https://docs.astral.sh/uv/), about 6 GB of free disk and
8 GB of free memory. The versions used are pinned in `uv.lock`.

```bash
uv sync
uv run python src/prepare_data.py
```

The generator is `mistralai/Mistral-7B-Instruct-v0.3`, quantized locally to 4 bits. Download the original weights from
Hugging Face, then:

```bash
uv run python scripts/quantize_model.py <path-to-mistral-snapshot> models/mistral-7b-instruct-v0.3-4bit
```

## Reproduce

```bash
uv run python src/run_experiment.py --split dev
uv run python src/compare_retrievers.py
uv run python src/run_experiment.py --split eval
uv run python src/analyze.py --split dev
uv run python src/analyze.py --split eval
uv run python report/build_report.py
uv run pytest
```

Runs resume from the last saved question. One full pass over the evaluation set takes several hours on an M3 Pro.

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

The gold answer is never shown to the model.

## Main settings

All settings are in [`config.json`](config.json) and all prompts in [`src/prompts.py`](src/prompts.py).

| Setting | Value |
|---|---|
| Questions | 120 development (30 per type), 240 evaluation (60 per type), no shared evidence sentences |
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
src/analyze.py            metrics, paired tests, failure attribution
results/                  question-level outputs and summaries
report/                   report source and PDF
```

## Use of AI tools

Claude Code (Anthropic) was used throughout this project: to help design the experiments, write and debug the code, run
the experiments, analyse the failures, and draft the README and report. All reported numbers come from the
experiment outputs stored in `results/`.
