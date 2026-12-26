# AI Agent – Project 2

## Impact of Tool Count and Grouping on LLM Selection Accuracy and Resource Consumption

### 1. Project Overview

This project investigates how different tool grouping strategies affect operation selection accuracy, token consumption, and response latency in a locally deployed Large Language Model (LLM).

The experiment evaluates three tool configurations across three question difficulty levels while keeping the underlying operations consistent.

### 2. Technical Infrastructure

| Component | Technology |
|---|---|
| Model | Qwen3.5:9b |
| Inference Server | Ollama |
| API | Ollama Python library (`ollama.chat`) |
| Programming Language | Python |
| Development Environment | PyCharm |
| Version Control | Git and GitHub |
| Mathematics Library | SymPy |
| Package Management | uv |
| Execution | Local inference |

### 3. Tool Configurations

| Configuration | Available Tools | Operations per Tool | Total Operations |
|---|---:|---:|---:|
| 30-in-1 | 1 | 30 | 30 |
| 10-in-3 | 3 | 10 | 30 |
| 1-in-30 | 30 | 1 | 30 |

All configurations provide the same 30 operations. The tool grouping and schema representation differ.

Tools are defined manually as Python functions, and the Ollama library derives the schemas from their signatures and docstrings.

**Known limitation:** The experiment is meant to compare the same 30 tools grouped three ways, but 1-in-30 currently gets only 22. The other 8 are written, but never added to the list in `run_experiment.py`, so this configuration can fail questions simply because the right tool is not there.

Missing: higher_order_derivative, partial_derivative, numerical_root, solve_ode, eigenvectors, linear_system, jacobian, hessian.

### 4. Implemented Functions

**Category A – Arithmetic & Scientific Math**

add, subtract, multiply, divide, power, nth_root, logarithm, exponential, sine, cosine

**Category B – Calculus & Equation Solving**

derivative, higher_order_derivative, partial_derivative, indefinite_integral, definite_integral, limit, solve_equation, numerical_root, solve_ode, taylor_series

**Category C – Linear Algebra**

matrix_multiply, matrix_inverse, matrix_transpose, determinant, matrix_rank, eigenvalues, eigenvectors, linear_system, jacobian, hessian

### 5. Test Dataset

`test_cases.csv` contains 90 English-language questions: one normal, one hard and one very hard question for each of the 30 operations.

| Category | Normal | Hard | Very Hard | Total |
|---|---:|---:|---:|---:|
| Arithmetic & Scientific Math | 10 | 10 | 10 | 30 |
| Calculus & Equation Solving | 10 | 10 | 10 | 30 |
| Linear Algebra | 10 | 10 | 10 | 30 |
| Total | 30 | 30 | 30 | 90 |

Each question instructs the model to use exactly one tool and has an expected operation as ground truth, which is not provided to the model.

### 6. Experimental Design

| Parameter | Value |
|---|---|
| Model | Qwen3.5:9b |
| Operations | 30 |
| Tool configurations | 3 |
| Difficulty levels | 3 |
| Questions in the reported run | 12 (4 per difficulty, randomly sampled) |
| Repetitions | 1 |
| Inference parameters | Ollama defaults |

Every configuration receives the same questions. Selected tools are executed, and results are returned to the model in a loop until it gives a final answer.

### 7. Evaluation Metrics

| Metric | Description | Objective |
|---|---|---|
| Operation Selection Accuracy | Percentage of correctly selected operations | Maximize |
| Input Tokens | Input tokens of the first request | Minimize |
| Output Tokens | Generated tokens of the first request | Minimize |
| Latency | Response time of the first request | Minimize |

**Accuracy:**

Accuracy = Correct Selections / Total Tests × 100

GPU utilization, energy consumption and numerical correctness of answers are outside the evaluation scope.

### 8. Accuracy Evaluation

A test scores 1 if the last selected operation matches the expected one and no tool raised an exception, otherwise 0.

Accuracy is summarized per tool configuration.

### 9. Resource Measurement

Token usage is extracted from the Ollama response (`prompt_eval_count`, `eval_count`).

Latency is measured using Python's `time.perf_counter()`.

All measurements are recorded per test in `all_experiment_results.csv`.

### 10. Project Structure

```text
AI-Agent-Project2/
├── tools/
│   ├── __init__.py
│   ├── common.py
│   ├── tools_1_in_30.py
│   ├── tools_10_in_3.py
│   └── tools_30_in_1.py
├── main.py
├── monitoring.py
├── run_experiment.py
├── test_cases.csv
├── all_experiment_results.csv
├── pyproject.toml
├── uv.lock
└── .gitignore
```

### 11. Component Responsibilities

| Component | Responsibility |
|---|---|
| tools/ | Functions and the three tool configurations |
| monitoring.py | Token usage and latency measurement |
| run_experiment.py | Model communication, tool loop, accuracy evaluation |
| test_cases.csv | Test questions and ground truth |
| all_experiment_results.csv | Experiment results |
| main.py | Client with fixed settings; not used by the current experiment |

### 12. Installation

```bash
git clone -b ollama-harness https://github.com/SIASM/AI-Agent-Project2.git
cd AI-Agent-Project2
uv sync
ollama pull qwen3.5:9b
```

### 13. Running the Experiment

```bash
uv run run_experiment.py
```

The current code samples 6 questions (2 per difficulty), resulting in 18 tests. Each run overwrites `all_experiment_results.csv`.

### 14. Preliminary Results

12 questions per configuration:

| Configuration | Accuracy | Mean Input Tokens | Mean Output Tokens | Mean Latency |
|---|---:|---:|---:|---:|
| 30-in-1 | 91.7% (11/12) | 806 | 326 | 15.6 s |
| 10-in-3 | 91.7% (11/12) | 697 | 389 | 16.4 s |
| 1-in-30 | 75.0% (9/12)* | 1771 | 247 | 12.2 s |

\* All three failures expected a tool that was not registered (see Section 3), so this value is not comparable.

These results are exploratory and do not establish the best configuration.

### 15. Planned Evaluation

The final analysis will compare:

- Overall accuracy across configurations
- Accuracy across difficulty levels and function categories
- Average token consumption
- Average response latency

The objective is to identify the most effective and efficient tool grouping strategy.

### 16. Current Project Status

| Phase | Status |
|---|---|
| Technical Infrastructure | Completed |
| Function Implementation | Completed |
| Tool Schema Implementation | 1-in-30 registration incomplete |
| Test Dataset – 90 Questions | Prepared |
| Experiment Automation | Implemented |
| Preliminary Run (12 questions) | Completed |
| Full Experiment | Pending |
| Evaluation and Visualization | Pending |
