AI task for Machine Learning research
===

# Introduction

Machine Learning agents have been developed extensivelive including:
- MLE-STAR (Google): Wins Kaggle competitions by combining search for models with targeted code refinement for ML pipeline components, automating much of the ML engineering process. [1]
- MLE-Agent (Open-Source): Provides autonomous baselines, integrates with arXiv/Papers with Code, and offers smart debugging and MLOps tools. [2]

Frameworks like MLAgentBench [3] and LME-Bench [4] evaluate agents on diverse, realistic ML tasks, moving beyond abstract puzzles. 

Due to the simplistic format of our coding challenge (only LLM with tool calling instead of complex agent), I will simplify some of the dataset to cater for 1 simple task. I will focus on a new specialized topic which is reading LLM papers and performing two tasks:
Task 1: read paper to identify parameters to tune to reduce overfitting
Task 2: write code for hyper parameter searching for the parameter in task 1


References:
[1] https://research.google/blog/mle-star-a-state-of-the-art-machine-learning-engineering-agents/
[2] https://github.com/google/adk-samples/tree/main/python/agents/machine-learning-engineering
[3] https://github.com/snap-stanford/MLAgentBench

Setup instructions:

1. Clone the repository:
   ```
   git clone https://github.com/preferencemodel/hello-py.git
   ```

2. Navigate to the project directory:
   ```
   cd hello-py
   ```

3. Set up `ANTHROPIC_API_KEY` environment variable:
   ```
   export ANTHROPIC_API_KEY=your_api_key_here
   ```

4. Run the agent:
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
