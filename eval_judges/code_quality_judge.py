import json
import logging
import os
from pathlib import Path
from typing import Any

from anthropic import Anthropic
from pydantic import BaseModel, Field

# Get the base directory
BASEDIR = Path(__file__).parent.parent.resolve()

import dotenv

dotenv.load_dotenv(override=True)
LLM_MODEL = os.getenv("LLM_MODEL_SMALL")

# Set up logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.propagate = True  # Also propagate to root logger

# Add handlers if they don't exist (fallback in case root logger isn't configured)
if not logger.handlers:
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "[%(asctime)s - %(name)s - %(levelname)s - %(filename)s - %(lineno)d] %(message)s"
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)


class CodeQualityScore(BaseModel):
    """Pydantic model for structured output from the LLM judge."""

    overall_score: float = Field(
        description="Overall code quality score from 0.0 to 1.0",
        ge=0.0,
        le=1.0,
    )
    correctness_score: float = Field(
        description="Score for code correctness (syntax, logic, imports) from 0.0 to 1.0",
        ge=0.0,
        le=1.0,
    )
    completeness_score: float = Field(
        description="Score for code completeness (all required components present) from 0.0 to 1.0",
        ge=0.0,
        le=1.0,
    )
    best_practices_score: float = Field(
        description="Score for following best practices (error handling, logging, structure) from 0.0 to 1.0",
        ge=0.0,
        le=1.0,
    )
    explanation: str = Field(
        description="Brief explanation of the scores and any notable issues or strengths"
    )


def judge_code_quality(
    tool_output: dict[str, Any],
    threshold: float = 0.5,
) -> tuple[bool, float, dict[str, Any]]:
    """
    Judge the code quality of the output from read_code_and_optimize_tool.
    
    Args:
        tool_output: Output dictionary from read_code_and_optimize_tool with 'output_file' key
        threshold: Minimum score to pass (default 0.5)
    
    Returns:
        Tuple of (passed: bool, overall_score: float, details: dict)
    """
    # Check if tool output indicates success
    if tool_output.get("status") != "success":
        logger.warning(f"Tool output status is not 'success': {tool_output.get('status')}")
        return False, 0.0, {
            "error": f"Tool output status: {tool_output.get('status')}",
            "message": tool_output.get("message", "Unknown error"),
        }

    # Get the output file path
    output_file = tool_output.get("output_file")
    if not output_file:
        logger.error("No output_file in tool output")
        return False, 0.0, {"error": "No output_file in tool output"}

    output_path = Path(output_file)
    if not output_path.exists():
        logger.error(f"Output file does not exist: {output_path}")
        return False, 0.0, {"error": f"Output file does not exist: {output_path}"}

    # Read the generated code
    try:
        with open(output_path, "r", encoding="utf-8") as f:
            generated_code = f.read()
    except Exception as e:
        logger.error(f"Error reading output file: {e}")
        return False, 0.0, {"error": f"Error reading output file: {str(e)}"}

    if not generated_code.strip():
        logger.error("Generated code is empty")
        return False, 0.0, {"error": "Generated code is empty"}

    # Get parameters that were supposed to be tuned
    parameters_tuned = tool_output.get("parameters_tuned", [])

    # Create the prompt for the LLM judge
    schema = CodeQualityScore.model_json_schema()
    prompt = f"""You are an expert code reviewer evaluating a Python script generated for hyperparameter tuning.

The script was generated to tune the following parameters: {', '.join(parameters_tuned) if parameters_tuned else 'various hyperparameters'}

Evaluate the code on the following dimensions:

1. **Correctness** (0.0-1.0): 
   - Is the code syntactically correct?
   - Are imports correct and available?
   - Is the logic sound?
   - Are there any obvious bugs or errors?

2. **Completeness** (0.0-1.0):
   - Does it implement a hyperparameter tuning loop (Optuna or grid search)?
   - Does it include a training function?
   - Does it properly import and use the original model?
   - Does it save results (best hyperparameters)?
   - Does it have a main block to run the optimization?

3. **Best Practices** (0.0-1.0):
   - Error handling (try-except blocks where appropriate)
   - Logging for tracking progress
   - Code organization and structure
   - Proper use of Optuna or similar frameworks
   - Resource management (device handling, etc.)

4. **Overall Score** (0.0-1.0):
   - Weighted average considering all dimensions, with correctness being most important

Generated code:
```python
{generated_code}
```

Return ONLY valid JSON matching this schema:
{json.dumps(schema, indent=2)}

Do not include any markdown formatting or explanations outside the JSON."""

    # Initialize the Anthropic client
    client = Anthropic()

    # Make the API call with structured output
    try:
        logger.info(f"Sending code quality evaluation request to Anthropic API for file '{output_path.name}'")
        response = client.messages.create(
            model=LLM_MODEL,
            max_tokens=2000,
            messages=[
                {"role": "user", "content": prompt}
            ],
        )

        # Extract the text content from the response
        response_text = ""
        for content_block in response.content:
            if content_block.type == "text":
                response_text += content_block.text

        # Log the raw response
        logger.info(
            f"LLM response for code quality evaluation of '{output_path.name}': {response_text[:500]}..."
        )

        # Extract JSON from response, handling various formats
        def extract_json_from_text(text: str) -> str:
            """Extract JSON content from text, handling markdown blocks and extra text."""
            text = text.strip()

            # Strategy 1: Remove markdown code blocks if present
            if text.startswith("```"):
                # Find the end of the opening markdown block (could be ```json, ```, etc.)
                first_newline = text.find("\n")
                if first_newline != -1:
                    text = text[first_newline + 1 :]
            if text.endswith("```"):
                text = text[:-3].strip()

            # Strategy 2: Find JSON object boundaries by looking for first { and last }
            # This handles cases where there's extra text before/after the JSON
            first_brace = text.find("{")
            last_brace = text.rfind("}")

            if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
                text = text[first_brace : last_brace + 1]

            return text.strip()

        # Extract JSON content
        json_text = extract_json_from_text(response_text)

        # Parse the JSON response and validate with Pydantic model
        try:
            json_data = json.loads(json_text)
            result = CodeQualityScore(**json_data)
        except (json.JSONDecodeError, Exception) as parse_error:
            logger.error(f"Failed to parse JSON response: {parse_error}")
            logger.error(f"Extracted JSON text: {json_text[:500]}")
            logger.error(f"Original response text: {response_text[:500]}")
            return False, 0.0, {
                "error": f"Could not parse JSON response. Error: {str(parse_error)}. Response: {json_text[:200]}...",
            }

        # Determine if it passes
        passed = result.overall_score >= threshold

        details = {
            "overall_score": result.overall_score,
            "correctness_score": result.correctness_score,
            "completeness_score": result.completeness_score,
            "best_practices_score": result.best_practices_score,
            "explanation": result.explanation,
            "threshold": threshold,
            "output_file": str(output_path),
        }

        logger.info(
            f"Code quality evaluation: overall={result.overall_score:.3f}, "
            f"correctness={result.correctness_score:.3f}, "
            f"completeness={result.completeness_score:.3f}, "
            f"best_practices={result.best_practices_score:.3f}, "
            f"passed={passed}"
        )

        return passed, result.overall_score, details

    except Exception as e:
        logger.error(f"Error calling LLM for code quality evaluation: {str(e)}")
        return False, 0.0, {
            "error": f"Error calling LLM: {str(e)}",
        }


# For testing purposes
if __name__ == "__main__":
    # Test with example data
    test_output = {
        "status": "success",
        "message": "Hyperparameter tuning code generated successfully",
        "output_file": str(BASEDIR / "output" / "docformer.py"),
        "parameters_tuned": ["learning_rate", "dropout", "batch_size"],
    }

    passed, score, details = judge_code_quality(
        tool_output=test_output,
        threshold=0.5,
    )

    print(f"Passed: {passed}")
    print(f"Score: {score:.3f}")
    print(f"Details: {details}")
