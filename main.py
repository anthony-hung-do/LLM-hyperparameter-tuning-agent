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
from eval_judges.read_paper_parameters_judge import judge_read_paper_parameters
from eval_judges.code_quality_judge import judge_code_quality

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
NUM_RUNS_PER_QUESTION = 10  # Number of parallel runs for each question
JUDGE_READ_PAPER_THRESHOLD = 0.6
JUDGE_CODE_QUALITY_THRESHOLD = 0.5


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
        - read_paper_result: The result from read_paper_tool if it was called, otherwise None
    """
    client = AsyncAnthropic()
    messages: list[MessageParam] = [{"role": "user", "content": user_message}]
    
    # Track tool results for judging
    read_paper_result: dict[str, Any] | None = None
    read_code_and_optimize_result: dict[str, Any] | None = None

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
                        # Store result for judging
                        read_paper_result = result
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
                        # Store result for judging
                        read_code_and_optimize_result = result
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
                return {
                    "read_paper_result": read_paper_result,
                    "read_code_and_optimize_result": read_code_and_optimize_result,
                }
        else:
            # No tool use, conversation might be complete
            if verbose:
                logger.info("\nNo tool use in response, ending loop.")
            break

    if verbose:
        logger.info(f"\nReached maximum steps ({max_steps}) without submitting answer.")
    return {
        "read_paper_result": read_paper_result,
        "read_code_and_optimize_result": read_code_and_optimize_result,
    }


async def run_single_test(
    test_case_id: str,
    run_id: int,
    num_runs: int,
    system_prompt: str,
    user_message: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    expected_answer: str,
    verbose: bool = False,
) -> tuple[str, int, bool, dict[str, Any] | None, dict[str, Any] | None]:
    if verbose:
        logger.info(f"\n\n{'=' * 20} TEST CASE {test_case_id} - RUN {run_id}/{num_runs} {'=' * 20}")

    results = await run_agent_loop(
        system_prompt=system_prompt,
        user_message=user_message,
        tools=tools,
        tool_handlers=tool_handlers,
        max_steps=MAX_STEPS,
        verbose=verbose,
    )

    # Extract results from both tools
    read_paper_result = results.get("read_paper_result") if isinstance(results, dict) else None
    read_code_and_optimize_result = results.get("read_code_and_optimize_result") if isinstance(results, dict) else None

    # Judge the read_paper_tool output if we have both the result and target parameters
    read_paper_judge_result = None
    code_quality_judge_result = None
    success = False
    result_parameters = None
    
    # Judge read_paper_tool output
    if read_paper_result is not None and isinstance(read_paper_result, dict) and read_paper_result.get("parameters") and expected_answer:
        try:
            passed, similarity_score, details = judge_read_paper_parameters(
                tool_output=read_paper_result,
                target_parameters_str=expected_answer,
                threshold=JUDGE_READ_PAPER_THRESHOLD,
            )
            read_paper_judge_result = {
                "passed": passed,
                "similarity_score": similarity_score,
                "details": details,
            }
            result_parameters = read_paper_result.get("parameters", [])
            if verbose:
                logger.info(f"\nRead Paper Judge Result:")
                logger.info(f"  Passed: {passed}")
                logger.info(f"  Similarity Score: {similarity_score:.3f}")
                logger.info(f"  Details: {details}")
        except Exception as e:
            logger.error(f"Error judging read_paper_tool output: {e}")
            result_parameters = read_paper_result.get("parameters", []) if isinstance(read_paper_result, dict) else []
            read_paper_judge_result = {"error": str(e)}
    else:
        if isinstance(read_paper_result, dict):
            result_parameters = read_paper_result.get("parameters", [])

    # Judge read_code_and_optimize_tool output
    if read_code_and_optimize_result is not None and isinstance(read_code_and_optimize_result, dict):
        try:
            passed, score, details = judge_code_quality(
                tool_output=read_code_and_optimize_result,
                threshold=JUDGE_CODE_QUALITY_THRESHOLD,
            )
            code_quality_judge_result = {
                "passed": passed,
                "overall_score": score,
                "details": details,
            }
            if verbose:
                logger.info(f"\nCode Quality Judge Result:")
                logger.info(f"  Passed: {passed}")
                logger.info(f"  Overall Score: {score:.3f}")
                logger.info(f"  Details: {details}")
        except Exception as e:
            logger.error(f"Error judging read_code_and_optimize_tool output: {e}")
            code_quality_judge_result = {"error": str(e)}

    # Determine overall success - BOTH judges must pass for success
    if read_paper_judge_result and code_quality_judge_result:
        success = read_paper_judge_result.get("passed", False) and code_quality_judge_result.get("passed", False)
    else:
        # If we don't have both judges, the run fails
        success = False

    if success:
        logger.info(f"✓ Test Case {test_case_id} - Run {run_id}/{num_runs}: SUCCESS")
        if read_paper_judge_result:
            logger.info(f"  Read Paper Judge: Passed")
        if code_quality_judge_result:
            logger.info(f"  Code Quality Judge: Passed")
    else:
        logger.info(f"✗ Test Case {test_case_id} - Run {run_id}/{num_runs}: FAILURE")
        if read_paper_judge_result:
            logger.info(f"  Read Paper Judge: {'Passed' if read_paper_judge_result.get('passed') else 'Failed'}")
        if code_quality_judge_result:
            logger.info(f"  Code Quality Judge: {'Passed' if code_quality_judge_result.get('passed') else 'Failed'}")

    return test_case_id, run_id, success, read_paper_judge_result, code_quality_judge_result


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

    # Run tests sequentially (one question at a time)
    all_results = []
    for test_case in test_cases:
        test_case_id = test_case["test_case_id"]
        question = test_case["question"]
        expected_answer = test_case.get("target_parameters", "")
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Processing Test Case {test_case_id}: {question[:60]}...")
        logger.info(f"Running {NUM_RUNS_PER_QUESTION} parallel runs for this question...")
        
        # Create tasks for parallel execution of multiple runs
        tasks = [
            run_single_test(
                test_case_id=test_case_id,
                run_id=run_id + 1,
                num_runs=NUM_RUNS_PER_QUESTION,
                system_prompt=prompt_template,
                user_message=question,
                tools=tools_description,
                tool_handlers=tool_handlers,
                expected_answer=expected_answer,
                verbose=VERBOSE,
            )
            for run_id in range(NUM_RUNS_PER_QUESTION)
        ]
        
        # Run all tasks for this test case in parallel
        test_case_results = []
        for coro in asyncio.as_completed(tasks):
            result = await coro
            test_case_results.append(result)
            all_results.append(result)
        
        # Calculate success rate for this test case
        test_case_successes = sum(1 for _, _, success, _, _ in test_case_results if success)
        test_case_pass_rate = (test_case_successes / NUM_RUNS_PER_QUESTION) * 100 if NUM_RUNS_PER_QUESTION > 0 else 0
        
        logger.info(f"\nTest Case {test_case_id} Summary: {test_case_successes}/{NUM_RUNS_PER_QUESTION} passed ({test_case_pass_rate:.1f}%)")

    # Calculate overall statistics
    total_runs = len(all_results)
    total_successes = sum(1 for _, _, success, _, _ in all_results if success)
    total_test_cases = len(test_cases)
    
    # Calculate pass rate per test case (at least one success)
    test_cases_with_success = 0
    for test_case in test_cases:
        test_case_id = test_case["test_case_id"]
        test_case_results = [r for r in all_results if r[0] == test_case_id]
        if any(success for _, _, success, _, _ in test_case_results):
            test_cases_with_success += 1
    
    overall_pass_rate = (total_successes / total_runs) * 100 if total_runs > 0 else 0
    test_case_pass_rate = (test_cases_with_success / total_test_cases) * 100 if total_test_cases > 0 else 0

    # Print detailed results grouped by test case
    logger.info("\nDetailed Results (grouped by test case):")
    for test_case in test_cases:
        test_case_id = test_case["test_case_id"]
        test_case_results = [r for r in all_results if r[0] == test_case_id]
        test_case_successes = sum(1 for _, _, success, _, _ in test_case_results if success)
        logger.info(f"\n  Test Case {test_case_id}: {test_case_successes}/{len(test_case_results)} runs passed")
        for test_case_id, run_id, success, read_paper_judge, code_quality_judge in test_case_results:
            status = "✓" if success else "✗"
            judge_info = []
            if read_paper_judge:
                paper_passed = read_paper_judge.get("passed", False)
                judge_info.append(f"ReadPaper={'PASS' if paper_passed else 'FAIL'}")
            if code_quality_judge:
                code_passed = code_quality_judge.get("passed", False)
                judge_info.append(f"CodeQuality={'PASS' if code_passed else 'FAIL'}")
            judge_str = ", ".join(judge_info) if judge_info else "No judge results"
            logger.info(f"    {status} Test Case {test_case_id} - Run {run_id}: {judge_str}")

    logger.info(f"\n{'=' * 60}")
    logger.info("Overall Test Results Summary:")
    logger.info(f"  Total Test Cases: {total_test_cases}")
    logger.info(f"  Total Runs: {total_runs} ({NUM_RUNS_PER_QUESTION} runs per test case)")
    logger.info(f"  Total Successful Runs: {total_successes}/{total_runs}")
    logger.info(f"  Overall Run Pass Rate: {overall_pass_rate:.1f}%")
    logger.info(f"  Test Cases with at least one success: {test_cases_with_success}/{total_test_cases}")
    logger.info(f"  Test Case Pass Rate: {test_case_pass_rate:.1f}%")
    logger.info(f"  Note: A run is successful only if BOTH judges pass")
    logger.info(f"{'=' * 60}")
    

if __name__ == "__main__":
    asyncio.run(main())

 
