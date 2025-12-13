import asyncio
import json
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, Callable, TypedDict
import os
from anthropic import AsyncAnthropic
from anthropic.types import MessageParam, ToolUnionParam

from tools.read_paper_tool import read_paper_tool_description, read_paper_tool
from tools.read_code_and_optimize_tool import read_code_and_optimize_description, read_code_and_optimize_tool

from pathlib import Path

# environment variables
from dotenv import load_dotenv
load_dotenv(override=True)

BASEDIR = Path(__file__).parent.resolve()

# import logging and create a logger that log to both console and file
import logging
# 1. Get a logger instance
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)  # Set the logger's level to DEBUG
# 2. Create a console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)  # Set console handler's level to INFO
# 3. Create a file handler
file_handler = logging.FileHandler(Path('logs') / 'main.log')
file_handler.setLevel(logging.INFO)  # Set file handler's level to DEBUG
# 4. Create a formatter
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# 5. Set formatter for handlers
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)
# 6. Add handlers to the logger
logger.addHandler(console_handler)
logger.addHandler(file_handler)

# constants
READ_PAPER_TOOL_NAME = "read_paper"
READ_CODE_AND_OPTIMIZE_TOOL_NAME = "read_code_and_optimize"
MAX_STEPS = 5
MODEL = os.getenv("LLM_MODEL_SMALL")
VERBOSE = True


def extract_question_from_prompt(prompt: str) -> str:
    """Extract the question from the prompt if it's in <question> tags."""
    import re
    match = re.search(r'<question>(.*?)</question>', prompt, re.DOTALL)
    if match:
        return match.group(1).strip()
    return "What parameters should be tuned to prevent overfitting?"


async def run_agent_loop(
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    max_steps: int = 20,
    model: str = MODEL,
    verbose: bool = True,
) -> Any | None:
    """
    Runs an agent loop with the given prompt and tools.

    Args:
        prompt: The initial prompt for the agent
        tools: List of tool definitions for Anthropic API
        tool_handlers: Dictionary mapping tool names to their handler functions
        max_steps: Maximum number of steps before stopping (default 5)
        model: The Anthropic model to use
        verbose: Whether to print detailed output (default True)

    Returns:
        The submitted answer if submit_answer was called, otherwise None
    """
    client = AsyncAnthropic()
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]

    for step in range(max_steps):
        if verbose:
            print(f"\n=== Step {step + 1}/{max_steps} ===")

        response = await client.messages.create(
            model=model, max_tokens=1000, tools=tools, messages=messages
        )

        # Track if we need to continue
        has_tool_use = False
        tool_results = []
        submitted_answer = None

        # Process the response
        for content in response.content:
            if content.type == "text":
                if verbose:
                    print(f"Assistant: {content.text}")
            elif content.type == "tool_use":
                has_tool_use = True
                tool_name = content.name

                if tool_name in tool_handlers:
                    if verbose:
                        print(f"Using tool: {tool_name}")

                    # Extract arguments based on tool
                    handler = tool_handlers[tool_name]
                    tool_input = content.input

                    # Call the appropriate tool handler
                    if tool_name == READ_PAPER_TOOL_NAME:
                        assert isinstance(tool_input, dict) and "paper_name" in tool_input
                        # Extract question from tool_input or from prompt context
                        question = tool_input.get("question")
                        if not question:
                            question = extract_question_from_prompt(prompt)
                        if verbose:
                            print("\nInput:")
                            print("```")
                            print(f"paper_name: {tool_input['paper_name']}")
                            print(f"question: {question}")
                            print("```")
                        result = handler(paper_name=tool_input["paper_name"], question=question)
                        if verbose:
                            print("\nOutput:")
                            print("```")
                            print(result)
                            print("```")
                    elif tool_name == READ_CODE_AND_OPTIMIZE_TOOL_NAME:
                        assert isinstance(tool_input, dict) and "code_file_name" in tool_input
                        # Parameters might be missing, use empty string as default
                        parameters = tool_input.get("parameters", "")
                        if verbose:
                            print("\nInput:")
                            print("```")
                            print(f"code_file_name: {tool_input['code_file_name']}")
                            print(f"parameters: {parameters}")
                            print("```")
                        result = handler(code_file_name=tool_input["code_file_name"], parameters=parameters)
                        submitted_answer = result if isinstance(result, str) else result.get("code_file_name", "Code optimized")
                        if verbose:
                            print("\nOutput:")
                            print("```")
                            print(result)
                            print("```")
                    else:
                        # Generic handler call
                        result = (
                            handler(**tool_input)
                            if isinstance(tool_input, dict)
                            else handler(tool_input)
                        )

                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": content.id,
                            "content": json.dumps(result),
                        }
                    )

        # If we have tool uses, add them to the conversation
        if has_tool_use:
            messages.append({"role": "assistant", "content": response.content})

            messages.append({"role": "user", "content": tool_results})

            # If an answer was submitted, return it
            if submitted_answer is not None:
                if verbose:
                    print(f"\nAgent submitted answer: {submitted_answer}")
                return submitted_answer
        else:
            # No tool use, conversation might be complete
            if verbose:
                print("\nNo tool use in response, ending loop.")
            break

    if verbose:
        print(f"\nReached maximum steps ({max_steps}) without submitting answer.")
    return None


async def run_single_test(
    run_id: int,
    num_runs: int,
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    expected_answer: Any,
    verbose: bool = False,
) -> tuple[int, bool, Any]:
    if verbose:
        print(f"\n\n{'=' * 20} RUN {run_id}/{num_runs} {'=' * 20}")

    result = await run_agent_loop(
        prompt=prompt,
        tools=tools,
        tool_handlers=tool_handlers,
        max_steps=5,
        verbose=verbose,
    )

    success = result == expected_answer

    if success:
        print(f"✓ Run {run_id}: SUCCESS - Got {result}")
    else:
        print(f"✗ Run {run_id}: FAILURE - Got {result}, expected {expected_answer}")

    return run_id, success, result


async def main(concurrent: bool = True):
    tools_description: list[ToolUnionParam] = [
        read_paper_tool_description,
        read_code_and_optimize_description,
    ]

    tool_handlers = {
        "read_paper": read_paper_tool,
        "read_code_and_optimize": read_code_and_optimize_tool,
    }

    # Run the test 10 times and track success rate
    num_runs = 2
    question = "What parameters should be tuned to prevent overfittingin the docformer paper?"
    expected_answer = "Code optimized"

    # Load prompt from prompt/prompt.md
    # TODO: use jinja2 template to customize prompt with variables
    prompt_path = BASEDIR / "prompt" / "prompt.md"
    with open(prompt_path, "r") as f:
        prompt = f.read()

    prompt += f"\n<question>{question}</question>"   

    execution_mode = "concurrently" if concurrent else "sequentially"
    print(f"Running {num_runs} test iterations {execution_mode}...")
    print("=" * 60)

    # Create all test coroutines
    tasks = [
        run_single_test(
            run_id=i + 1,
            num_runs=num_runs,
            prompt=prompt,
            tools=tools_description,
            tool_handlers=tool_handlers,
            expected_answer=expected_answer,
            verbose=False,
        )
        for i in range(num_runs)
    ]

    # Run concurrently or sequentially based on the flag
    if concurrent:
        # Process results as they complete
        results = []
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
    else:
        # Run sequentially by awaiting each task in order
        results = []
        for task in tasks:
            result = await task
            results.append(result)

    # Count successes
    successes = sum(1 for _, success, _ in results)

    # Calculate and display pass rate
    pass_rate = (successes / num_runs) * 100
    print(f"\n{'=' * 60}")
    print("Test Results:")
    print(f"  Passed: {successes}/{num_runs}")
    print(f"  Failed: {num_runs - successes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    # Set to True for concurrent execution, False for sequential execution
    asyncio.run(main(concurrent=True))

 
