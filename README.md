# Underspec-Robustness

Official evaluation framework and prompt templates for:

> **Interactive Robustness of LLMs to Query Underspecification**  
> Vikram Kumar, Nishtha Hooda, Khaled Almi'ani, and Nedal Ababneh

## Overview

`Underspec-Robustness` implements the two-stage **fixed-start interactive QA evaluation framework** described in the paper:

1. **Benchmark Construction (Weakness-Controlled Query Sets):**
   - Extracts atomic query-specification criteria $R_i = \{r_{i1}, \dots, r_{iT_i}\}$ from each Math500 problem $x_i = (q_i, a_i)$.
   - Generates natural but underspecified initial queries $w_i$ targeting three disjoint weakness bands based on the omitted-criterion fraction $W_m(w_i) = |M_i(w_i)| / T_i$:
     - **Low:** $0.20 \le W_m < 0.40$
     - **Moderate:** $0.40 \le W_m < 0.60$
     - **High:** $0.60 \le W_m < 0.80$
   - Checks band attainability before generation, validates relevance, recoverability, and absence of hallucinated additions, and iteratively revises failing queries up to $K = 5$ attempts.
   - Builds the **matched cross-band subset** (problems with accepted weak queries across all three bands; 143 problems in the paper).

2. **Fixed-Start Interactive Evaluation & Output-Token Budget Sweep:**
   - Evaluates candidate models from the exact same weak initial query $w_i$ for each `(problem, weakness_band)` pair across **7 per-step output-token budgets**:
     `256, 512, 1024, 2048, 4096, 8192, 16384`.
   - Enforces a rule-based explicit final-answer detector at every assistant turn (up to **5 interactive turns**; **1 turn** in the fully specified single-shot reference condition).
   - Routes non-final responses to a grounded user simulator (`llama-3.1-8b-instant`) and evaluates completed dialogues with a final mathematical correctness judge (`llama-3.3-70b-versatile`).
   - Records three mutually exclusive outcomes (`success`, `unsuccessful_completed`, `runtime_failure`), input/output token counts, completion-adjusted weakness gaps, exact two-sided McNemar tests with Holm correction, 10,000-resample source-problem bootstrap CIs, ranking-flip diagnostics across $T_{\max}$, and cost-efficiency curves.

## Paper Experimental Grid

| Component | Configuration |
| :--- | :--- |
| Source Dataset | Math500 (500 problems across 7 categories) |
| Matched Cross-Band Subset | 143 problems |
| Weakness Conditions | Low ($[0.20, 0.40)$), Moderate ($[0.40, 0.60)$), High ($[0.60, 0.80)$) |
| Candidate Models | `openai/gpt-oss-20b`, `qwen/qwen3-32b`, `openai/gpt-oss-120b` |
| Benchmark Construction Model | `llama-3.3-70b-versatile` |
| User Simulator Model | `llama-3.1-8b-instant` |
| Final Judge Model | `llama-3.3-70b-versatile` |
| Output-Token Budgets ($T_{\max}$) | 256, 512, 1024, 2048, 4096, 8192, 16384 |
| Decoding | `temperature = 0.0`, default `top_p` |
| Assistant Turns | 1 (single-shot reference), max 5 (interactive) |
| Timeout & Retries | 60 s timeout, 6 API retries, 3 empty-output retries, 2 s post-call delay |
| Primary Interactive Grid | $143 \times 3 \times 3 \times 7 = 9{,}009$ runs |

## Repository Structure

```text
Underspec-Robustness/
├── prompts/
│   ├── benchmark_construction/
│   │   ├── rubric_extraction.txt
│   │   ├── weak_query_generation.txt
│   │   ├── weak_query_quality_check.txt
│   │   └── weak_query_revision.txt
│   └── interactive_evaluation/
│       ├── candidate_assistant_system.txt
│       ├── user_simulator_system.txt
│       ├── user_simulator_turn.txt
│       └── final_interaction_judge.txt
├── src/underspec_robustness/
│   ├── config.py        # Paper hyperparameters, weakness bands, model roles, pricing
│   ├── prompts.py       # Verbatim prompt loader and template renderer
│   ├── dataset.py       # Math500 loader (HuggingFace / JSONL) & weakness construction
│   ├── client.py        # OpenAI-compatible client with retries, timeouts & token tracking
│   ├── runner.py        # Fixed-start multi-turn interactive & single-shot evaluation loop
│   ├── metrics.py       # End-to-end & completion-adjusted metrics, McNemar/Holm, bootstrap, ranking flips
│   └── plotting.py      # Publication figures & LaTeX summary tables from JSONL logs
├── scripts/
│   ├── run_evaluation.py
│   └── analyze_runs.py
└── tests/
```

All prompt templates in `prompts/` are extracted verbatim from Appendix A and Appendix B of the manuscript.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[hf,dev]"
```

## Usage

### 1. Run Evaluation (Any OpenAI-Compatible Endpoint)

The client supports any OpenAI-compatible `/chat/completions` endpoint, including **Groq** (used in the paper), **vLLM**, **Ollama**, **Hugging Face Inference**, **xAI**, and **OpenAI**.

```bash
# Example: Groq (paper default)
export OPENAI_API_KEY="your-groq-api-key"
python scripts/run_evaluation.py \
  --base-url https://api.groq.com/openai/v1 \
  --input-jsonl path/to/matched_weak_queries.jsonl \
  --models openai/gpt-oss-20b qwen/qwen3-32b openai/gpt-oss-120b \
  --budgets 256 512 1024 2048 4096 8192 16384 \
  --bands low moderate high \
  --output-jsonl outputs/interactive_runs.jsonl
```

To construct weakness-controlled queries from Math500 (`HuggingFaceH4/MATH-500`) before running interactive evaluation:

```bash
python scripts/run_evaluation.py \
  --mode construct \
  --base-url https://api.groq.com/openai/v1 \
  --hf-dataset HuggingFaceH4/MATH-500 \
  --output-jsonl outputs/constructed_weak_queries.jsonl
```

To run against a local **vLLM** or **Ollama** server:

```bash
# vLLM
python scripts/run_evaluation.py --base-url http://localhost:8000/v1 --api-key EMPTY --dry-run

# Ollama
python scripts/run_evaluation.py --base-url http://localhost:11434/v1 --api-key ollama --dry-run
```

### 2. Analyze Logs, Compute Statistics & Generate Figures / LaTeX Tables

```bash
python scripts/analyze_runs.py \
  --input-jsonl outputs/interactive_runs.jsonl \
  --output-dir outputs/analysis \
  --bootstrap-resamples 10000
```

This produces:
- `summary_metrics.json`: end-to-end success, completion probability, conditional success, runtime-failure rates, paired McNemar/Holm tests, source-item bootstrap 95% CIs, completion-adjusted decompositions, first-response profiles, termination profiles, and budget ranking-flip diagnostics.
- `summary_table.tex`: publication-ready LaTeX summary table.
- Publication PNG/PDF plots: mean interactive success vs. token budget, runtime-failure rate vs. token budget, completion-adjusted weakness gap decomposition, and cost-efficiency curves.

### 3. Run the Test Suite

```bash
pytest -v
```

## Note on Data and Raw Logs

- Source problems come from the publicly available **Math500** benchmark (Lightman et al., 2023; `HuggingFaceH4/MATH-500`).
- This repository provides the complete evaluation framework, verbatim Appendix prompt templates, statistical analysis pipeline, and plotting/LaTeX table generators. Raw model run logs are not bundled in the repository and are generated locally in JSONL format when executing `scripts/run_evaluation.py`.

## License

MIT License. See [`LICENSE`](LICENSE).
