import asyncio
import csv
import json
import logging
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, Callable, TypedDict
import os
from pathlib import Path

# Configure logging FIRST before importing tools
# This ensures all child loggers inherit the handlers
root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)

# Create console and file handlers
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
file_handler = logging.FileHandler(Path('logs') / 'main.log')
file_handler.setLevel(logging.INFO)

# Create formatter
log_formatter = logging.Formatter('[%(asctime)s - %(name)s - %(levelname)s - %(filename)s - %(lineno)d] %(message)s')
console_handler.setFormatter(log_formatter)
file_handler.setFormatter(log_formatter)

# Add handlers to root logger so all child loggers inherit them
if not root_logger.handlers:
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

# Now import tools (their loggers will inherit from root logger)
from anthropic import AsyncAnthropic
from anthropic.types import MessageParam, ToolUnionParam

from tools.read_paper_tool import read_paper_tool_description, read_paper_tool
from tools.read_code_and_optimize_tool import read_code_and_optimize_description, read_code_and_optimize_tool

# environment variables
from dotenv import load_dotenv
load_dotenv(override=True)

BASEDIR = Path(__file__).parent.resolve()

# Get logger for main module
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Main logger already configured above, handlers inherited from root logger

# constants
READ_PAPER_TOOL_NAME = "read_paper"
READ_CODE_AND_OPTIMIZE_TOOL_NAME = "read_code_and_optimize"
MAX_STEPS = 2
MODEL = os.getenv("LLM_MODEL_SMALL")
VERBOSE = True
NUM_RUNS_PER_QUESTION = 2  # Number of parallel runs for each question



async def run_agent_loop(
    system_prompt: str,
    user_message: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    max_steps: int = 20,
    model: str = MODEL,
    verbose: bool = True,
) -> Any | None:
    """
    Runs an agent loop with the given system prompt, user message, and tools.

    Args:
        system_prompt: The system prompt/instructions for the agent
        user_message: The user's question or message
        tools: List of tool definitions for Anthropic API
        tool_handlers: Dictionary mapping tool names to their handler functions
        max_steps: Maximum number of steps before stopping (default 5)
        model: The Anthropic model to use
        verbose: Whether to print detailed output (default True)

    Returns:
        The submitted answer if submit_answer was called, otherwise None
    """
    client = AsyncAnthropic()
    messages: list[MessageParam] = [{"role": "user", "content": user_message}]

    for step in range(max_steps):
        if verbose:
            logger.info(f"\n=== Step {step + 1}/{max_steps} ===")

        response = await client.messages.create(
            model=model, 
            max_tokens=1000, 
            system=system_prompt,
            tools=tools, 
            messages=messages
        )
        
        # Log the LLM response
        response_text = ""
        for content in response.content:
            if content.type == "text":
                response_text += content.text
            elif content.type == "tool_use":
                response_text += f"[Tool Use: {content.name}]"
        
        logger.info(f"LLM response at step {step + 1}: {response_text[:500]}...")
        
        # Track if we need to continue
        has_tool_use = False
        tool_results = []
        submitted_answer = None
        
        # Process the response
        for content in response.content:
            if content.type == "text":
                if verbose:
                    logger.info(f"Assistant: {content.text}")
            elif content.type == "tool_use":
                has_tool_use = True
                tool_name = content.name

                if tool_name in tool_handlers:
                    if verbose:
                        logger.info(f"Using tool: {tool_name}")

                    # Extract arguments based on tool
                    handler = tool_handlers[tool_name]
                    tool_input = content.input

                    # Call the appropriate tool handler
                    if tool_name == READ_PAPER_TOOL_NAME:
                        assert isinstance(tool_input, dict) and "paper_name" in tool_input
                        # Extract question from tool_input or from user message
                        question = tool_input.get("question")
                        if not question:
                            question = user_message
                        if verbose:
                            logger.info("\nInput:")
                            logger.info("```")
                            logger.info(f"paper_name: {tool_input['paper_name']}")
                            logger.info(f"question: {question}")
                            logger.info("```")
                        result = handler(paper_name=tool_input["paper_name"], question=question)
                        if verbose:
                            logger.info("\nOutput:")
                            logger.info("```")
                            logger.info(result)
                            logger.info("```")
                    elif tool_name == READ_CODE_AND_OPTIMIZE_TOOL_NAME:
                        assert isinstance(tool_input, dict) and "code_file_name" in tool_input
                        # Parameters might be missing, use empty string as default
                        parameters = tool_input.get("parameters", "")
                        if verbose:
                            logger.info("\nInput:")
                            logger.info("```")
                            logger.info(f"code_file_name: {tool_input['code_file_name']}")
                            logger.info(f"parameters: {parameters}")
                            logger.info("```")
                        result = handler(code_file_name=tool_input["code_file_name"], parameters=parameters)
                        # Check if result indicates success
                        if isinstance(result, dict):
                            submitted_answer = result.get("status") == "success" and result.get("output_file") is not None
                        else:
                            submitted_answer = result.get("status") == "success"
                        if verbose:
                            logger.info("\nOutput:")
                            logger.info("```")
                            logger.info(result)
                            logger.info("```")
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
                    logger.info(f"\nAgent submitted answer: {submitted_answer}")
                return submitted_answer
        else:
            # No tool use, conversation might be complete
            if verbose:
                logger.info("\nNo tool use in response, ending loop.")
            break

    if verbose:
        logger.info(f"\nReached maximum steps ({max_steps}) without submitting answer.")
    return None


async def run_single_test(
    test_case_id: str,
    run_id: int,
    num_runs: int,
    system_prompt: str,
    user_message: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    expected_answer: Any,
    verbose: bool = False,
) -> tuple[str, int, bool, Any]:
    if verbose:
        logger.info(f"\n\n{'=' * 20} TEST CASE {test_case_id} - RUN {run_id}/{num_runs} {'=' * 20}")

    result = await run_agent_loop(
        system_prompt=system_prompt,
        user_message=user_message,
        tools=tools,
        tool_handlers=tool_handlers,
        max_steps=MAX_STEPS,
        verbose=verbose,
    )

    success = result == expected_answer

    if success:
        logger.info(f"✓ Test Case {test_case_id} - Run {run_id}/{num_runs}: SUCCESS - Got {result}")
    else:
        logger.info(f"✗ Test Case {test_case_id} - Run {run_id}/{num_runs}: FAILURE - Got {result}, expected {expected_answer}")

    return test_case_id, run_id, success, result


async def main(concurrent: bool = True):
    tools_description: list[ToolUnionParam] = [
        read_paper_tool_description,
        read_code_and_optimize_description,
    ]

    tool_handlers = {
        "read_paper": read_paper_tool,
        "read_code_and_optimize": read_code_and_optimize_tool,
    }

    # Load prompt from prompt/prompt.md
    # TODO: use jinja2 template to customize prompt with variables
    prompt_path = BASEDIR / "prompt" / "prompt.md"
    with open(prompt_path, "r") as f:
        prompt_template = f.read()

    # Load test cases from CSV
    csv_path = BASEDIR / "data" / "eval_test_cases" / "eval_test_cases.csv"
    test_cases = []
    
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            test_cases.append({
                "test_case_id": row["test_case_id"],
                "question": row["question"],
                "target_parameters": row.get("target_parameters", ""),
            })
    
    logger.info(f"Loaded {len(test_cases)} test cases from {csv_path}")
    logger.info("=" * 60)
    
    # Expected answer is True (successful code generation)
    expected_answer = True
    num_runs = NUM_RUNS_PER_QUESTION

    # Run tests sequentially (one question at a time)
    all_results = []
    for test_case in test_cases:
        test_case_id = test_case["test_case_id"]
        question = test_case["question"]
        
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Processing Test Case {test_case_id}: {question[:60]}...")
        logger.info(f"Running {num_runs} parallel runs for this question...")
        
        # Create tasks for parallel execution of multiple runs
        tasks = [
            run_single_test(
                test_case_id=test_case_id,
                run_id=run_id + 1,
                num_runs=num_runs,
                system_prompt=prompt_template,
                user_message=question,
                tools=tools_description,
                tool_handlers=tool_handlers,
                expected_answer=expected_answer,
                verbose=VERBOSE,
            )
            for run_id in range(num_runs)
        ]
        
        # Run all tasks for this test case in parallel
        test_case_results = []
        for coro in asyncio.as_completed(tasks):
            result = await coro
            test_case_results.append(result)
            all_results.append(result)
        
        # Calculate success rate for this test case
        test_case_successes = sum(1 for _, _, success, _ in test_case_results if success)
        test_case_pass_rate = (test_case_successes / num_runs) * 100 if num_runs > 0 else 0
        logger.info(f"\nTest Case {test_case_id} Summary: {test_case_successes}/{num_runs} passed ({test_case_pass_rate:.1f}%)")

    # Calculate overall statistics
    total_runs = len(all_results)
    total_successes = sum(1 for _, _, success, _ in all_results if success)
    total_test_cases = len(test_cases)
    
    # Calculate pass rate per test case (at least one success)
    test_cases_with_success = 0
    for test_case in test_cases:
        test_case_id = test_case["test_case_id"]
        test_case_results = [r for r in all_results if r[0] == test_case_id]
        if any(success for _, _, success, _ in test_case_results):
            test_cases_with_success += 1
    
    overall_pass_rate = (total_successes / total_runs) * 100 if total_runs > 0 else 0
    test_case_pass_rate = (test_cases_with_success / total_test_cases) * 100 if total_test_cases > 0 else 0
    
    logger.info(f"\n{'=' * 60}")
    logger.info("Overall Test Results Summary:")
    logger.info(f"  Total Test Cases: {total_test_cases}")
    logger.info(f"  Total Runs: {total_runs} ({num_runs} runs per test case)")
    logger.info(f"  Total Successful Runs: {total_successes}/{total_runs}")
    logger.info(f"  Overall Run Pass Rate: {overall_pass_rate:.1f}%")
    logger.info(f"  Test Cases with at least one success: {test_cases_with_success}/{total_test_cases}")
    logger.info(f"  Test Case Pass Rate: {test_case_pass_rate:.1f}%")
    logger.info(f"{'=' * 60}")
    
    # Print detailed results grouped by test case
    logger.info("\nDetailed Results (grouped by test case):")
    for test_case in test_cases:
        test_case_id = test_case["test_case_id"]
        test_case_results = [r for r in all_results if r[0] == test_case_id]
        test_case_successes = sum(1 for _, _, success, _ in test_case_results if success)
        logger.info(f"\n  Test Case {test_case_id}: {test_case_successes}/{len(test_case_results)} runs passed")
        for test_case_id_result, run_id, success, result in test_case_results:
            status = "✓" if success else "✗"
            logger.info(f"    {status} Run {run_id}: {result}")


if __name__ == "__main__":
    asyncio.run(main())

 
