# AI task for Machine Learning research
===

## Introduction

Machine Learning agents have been developed extensivelive including:
- MLE-STAR (Google): Wins Kaggle competitions by combining search for models with targeted code refinement for ML pipeline components, automating much of the ML engineering process. [1]
- MLE-Agent (Open-Source): Provides autonomous baselines, integrates with arXiv/Papers with Code, and offers smart debugging and MLOps tools. [2]

- Frameworks like MLAgentBench [3] and LME-Bench [4] evaluate agents on diverse, realistic ML tasks, moving beyond abstract puzzles. 

Due to the time and format constraints of the challenge (only LLM with tool calling instead of complex agent),  I will focus on a new specialized topic of Document Image Classification. The agent performs two tasks:
- Task 1: read paper to identify parameters to tune to reduce overfitting
- Task 2: write code for hyper parameter searching for the parameter in task 1

In order to simplify evaluation judges, I use a similarity score to judge task 1, and use a LLM judge to judge the code quality in Task 2. The run is successful only if both judges pass.

References:
[1] https://research.google/blog/mle-star-a-state-of-the-art-machine-learning-engineering-agents/
[2] https://github.com/google/adk-samples/tree/main/python/agents/machine-learning-engineering
[3] https://github.com/snap-stanford/MLAgentBench

# Repository Structure

```
hello-py/
├── data/                      # Data directory containing inputs for the agent
│   ├── code/                  # Original model code files (Python implementations)
│   │   ├── docformer.py
│   │   ├── lilt.py
│   │   ├── tilt.py
│   │   └── ...
│   ├── papers/                # Research paper PDFs for parameter identification
│   │   ├── docformer.pdf
│   │   ├── lilt.pdf
│   │   └── ...
│   └── eval_test_cases/       # Evaluation test cases
│       └── eval_test_cases.csv
├── eval_judges/               # Evaluation judges for assessing agent outputs
│   ├── read_paper_parameters_judge.py  # Judges parameter identification (embedding similarity)
│   └── code_quality_judge.py            # Judges generated code quality (LLM-based)
├── tools/                     # Agent tools that can be called by the LLM
│   ├── read_paper_tool.py     # Tool to read papers and identify parameters
│   └── read_code_and_optimize_tool.py   # Tool to generate hyperparameter tuning code
├── output/                    # Generated output files (hyperparameter tuning scripts)
│   ├── docformer.py
│   ├── lilt.py
│   └── ...
├── prompt/                    # System prompts for the agent
│   └── prompt.md
├── logs/                      # Log files from agent execution
│   └── main.log
├── tests/                     # Unit tests
│   └── test_markdown_removal.py
├── main.py                    # Main entry point for running the agent
├── pyproject.toml             # Project dependencies and configuration
└── README.md                  # This file
```

## Folder Descriptions

- **`data/code/`**: Contains the original model implementation files. These are the base code files that the agent reads to understand the model structure before generating hyperparameter tuning scripts.

- **`data/papers/`**: Contains research paper PDFs corresponding to the models. The agent reads these papers to identify which hyperparameters should be tuned to address specific questions (e.g., preventing overfitting).

- **`data/eval_test_cases/`**: Contains evaluation test cases in CSV format. Each test case includes a question and target parameters that should be identified.

- **`eval_judges/`**: Contains evaluation judges that assess the quality of agent outputs:
  - `read_paper_parameters_judge.py`: Uses embedding similarity to compare identified parameters with target parameters
  - `code_quality_judge.py`: Uses an LLM to evaluate the quality of generated hyperparameter tuning code

- **`tools/`**: Contains the tools that the agent can call:
  - `read_paper_tool.py`: Reads a paper PDF and identifies relevant parameters based on a question
  - `read_code_and_optimize_tool.py`: Reads model code and generates a hyperparameter tuning script

- **`output/`**: Contains the generated hyperparameter tuning scripts. These are Python files that implement hyperparameter search (e.g., using Optuna) for the specified parameters.

- **`prompt/`**: Contains the system prompt that guides the agent's behavior and tool usage.

- **`logs/`**: Contains log files from agent execution, useful for debugging and monitoring.

- **`tests/`**: Contains unit tests for various components of the system.

## Setup Instructions

1. Clone the repository:
   ```
   git clone https://github.com/anthony-hung-do/LLM-hyperparameter-tuning-agent.git
   ```

2. Navigate to the project directory:
   ```
   cd LLM-hyperparameter-tuning-agent
   ```

3. Copy `.env-example` to `.env`, update `ANTHROPIC_API_KEY` and model names environment variables

4. Install dependencies:
   ```
   uv sync
   ```

5. Run the agent:
   ```
   uv run main.py
   ```


## Execution Modes

The test suite supports both concurrent and sequential execution. 

To change modes, edit the `concurrent` parameter at the bottom of `main.py`:

```python
asyncio.run(main(concurrent=True))
asyncio.run(main(concurrent=False))
```

When running concurrently, results print as they complete (not in run order) for faster overall execution.

## Running Tests

To run the unit tests using `uv`:

```bash
# Run all tests in the tests directory
uv run python -m unittest discover -s tests

# Run a specific test file
uv run python -m unittest tests.test_markdown_removal
```
