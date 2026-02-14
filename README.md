# CGDM Post-Processing for Forest-of-Thought

> Two-stage answer selection pipeline that extracts final answers from Forest-of-Thought results using majority voting and LLM-as-judge fallback.

## Overview

### What is this?

This pipeline post-processes the output of [Forest-of-Thought (FoT)](https://github.com/iamhankai/Forest-of-Thought) inference runs to select the best final answer for each math problem. Instead of relying on a single tree's output, it aggregates answers from all trees using a Consensus-Guided Decision Making (CGDM) strategy: first attempting majority voting, then falling back to an LLM expert judge for ambiguous cases.

### Why use this?

Forest-of-Thought generates multiple candidate answers per problem across several search trees (MCTS, CoT, ToT). Choosing the right answer from these candidates is a separate concern from generating them. This pipeline:

- **Decouples inference from answer selection** — re-evaluate answers without re-running expensive tree search
- **Handles ambiguity gracefully** — when majority voting ties, an expert judge (e.g., QwQ-32B) breaks the tie
- **Supports iterative improvement** — swap judge models, change voting strategies, or analyze failure modes cheaply

### When to use this?

Use this workflow after running FoT inference (the `FoT_Benchmark_Evaluation` workflow) when you need to:
- Aggregate answers from multi-tree FoT runs into a single prediction per problem
- Re-evaluate results with a different or stronger judge model
- Analyze which problems are easy (majority consensus) vs. hard (require expert judgment)
- Compute accuracy against ground truth for math benchmarks (MATH, GSM8K, AIME)

**Example use cases:**
- Run FoT inference once, then iterate on answer selection strategies without re-running inference
- Use a stronger model (QwQ-32B) as judge to improve accuracy on tie-breaking cases
- Generate bad-case lists for targeted analysis of model failure modes

---

## Quick Start

### Prerequisites

- Python 3.10+
- FoT result JSON file (output from Forest-of-Thought inference)
- Ground truth JSONL dataset file (e.g., `math/test.jsonl`)
- (Optional) GPU with a HuggingFace model checkpoint for the judge step

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-iamhankai-forest-of-thought-cgdm-post-processing.git
cd workflow-iamhankai-forest-of-thought-cgdm-post-processing
pip install -r requirements.txt
```

### Basic Usage

**Step 1: Run majority voting (first pass)**
```bash
python scripts/run_pipeline.py \
    --input path/to/fot_results.json \
    --dataset path/to/math/test.jsonl \
    --output-dir output/
```

This produces:
- `output/summary.json` — accuracy statistics
- `output/need_model_judge.json` — problems that need expert judgment
- `output/badcase_list.json` — incorrect predictions for analysis

**Step 2: Run model judge fallback (second pass, optional)**
```bash
# With a real model (requires GPU):
python scripts/run_judge.py \
    --model-path /path/to/QwQ-32B-Preview \
    --input output/need_model_judge.json

# Or test the pipeline without a GPU:
python scripts/run_judge.py --mock
```

---

## Project Structure

```
workflow-iamhankai-forest-of-thought-cgdm-post-processing/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Pipeline configuration
├── scripts/
│   ├── run_pipeline.py           # Main entry: voting + evaluation
│   ├── run_judge.py              # Model judge fallback
│   └── evaluate.py               # Standalone accuracy evaluation
└── src/
    ├── __init__.py
    ├── extraction/               # Answer extraction from raw LLM text
    │   ├── __init__.py
    │   ├── answer_extractor.py   # Multi-format answer extraction
    │   └── normalizer.py         # Label cleaning and normalization
    ├── voting/                   # Majority voting logic
    │   ├── __init__.py
    │   └── majority.py           # Frequency-based voting
    ├── judge/                    # LLM-as-judge fallback
    │   ├── __init__.py
    │   ├── model_judge.py        # Judge orchestration
    │   └── pipeline_wrapper.py   # HuggingFace model wrapper
    ├── evaluation/               # Accuracy evaluation
    │   ├── __init__.py
    │   ├── equivalence.py        # String and symbolic equivalence
    │   └── math_verify.py        # MATH benchmark verification
    └── utils/
        ├── __init__.py
        └── io.py                 # File I/O utilities
```

**Why this structure?** This is a post-processing/evaluation pipeline with distinct stages: extraction, voting, judging, and evaluation. Each stage is a separate concern with its own module. The `scripts/` directory provides clear entry points for each stage, allowing users to run the full pipeline or individual steps independently.

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--input` | Path to FoT result JSON file | (required) |
| `--dataset` | Path to ground truth JSONL file | (required) |
| `--output-dir` | Directory for output files | `output/` |
| `--max-samples` | Limit ground truth samples (0=all) | `0` |
| `--model-path` | Judge model checkpoint path | (none) |
| `--model-type` | Judge model architecture | `qwen` |
| `--mock` | Use mock judge (no GPU needed) | `false` |

### Configuration File

Edit `config/default.yaml` to set defaults:

```yaml
input_file: "path/to/fot_results.json"
dataset_path: "path/to/math/test.jsonl"
output_dir: "output"

judge:
  model_path: "/path/to/QwQ-32B-Preview"
  model_type: "qwen"
```

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Input Data

You need two files:
- **FoT Results**: A JSON file produced by the Forest-of-Thought `run_with_mcf_stop_noearly.py` script. This contains per-problem records with tree answers, exploration rewards, and raw answer strings.
- **Ground Truth Dataset**: A JSONL file where each line has an `"answer"` field (e.g., MATH `test.jsonl`).

#### 2. First Pass: Majority Voting

```bash
python scripts/run_pipeline.py \
    --input fot_results.json \
    --dataset math_test.jsonl \
    --output-dir output/ \
    --verbose
```

The pipeline:
1. Loads all tree answers for each problem
2. Extracts normalized labels (handles `\boxed{}`, `####`, "The answer is", etc.)
3. Runs majority voting — if one answer dominates, it's selected
4. Flags ties and placeholder answers for the judge
5. Evaluates resolved answers against ground truth

#### 3. Second Pass: Model Judge (Optional)

For problems where voting was inconclusive:

```bash
python scripts/run_judge.py \
    --model-path /path/to/QwQ-32B-Preview \
    --input output/need_model_judge.json \
    --output output/model_choose_results.json
```

The judge:
1. Receives each question and all candidate answers
2. Acts as a mathematics expert to select the best answer
3. Falls back to generating a fresh answer if selection fails

#### 4. Re-evaluate with Different Methods

```bash
python scripts/evaluate.py \
    --predictions output/model_choose_results.json \
    --method grade_answer
```

Supported methods:
- `check` — Multi-strategy comparison (default)
- `is_equiv` — String normalization + comparison
- `grade_answer` — Full MATH benchmark protocol with sympy

### Advanced Options

**Limit evaluation to first N problems:**
```bash
python scripts/run_pipeline.py --input results.json --dataset test.jsonl --max-samples 100
```

**Debug mode with full logging:**
```bash
python scripts/run_pipeline.py --input results.json --dataset test.jsonl -v
```

---

## References

- [Forest-of-Thought: Scaling Test-Time Compute for LLM Reasoning](https://arxiv.org/abs/2412.09078)
- [Forest-of-Thought GitHub Repository](https://github.com/iamhankai/Forest-of-Thought)
- [MATH Benchmark](https://github.com/hendrycks/math)

---

## License

This project is based on the [Forest-of-Thought](https://github.com/iamhankai/Forest-of-Thought) codebase. Please refer to the original repository for license terms.
