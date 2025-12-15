import json
import logging
from pathlib import Path
from anthropic import Anthropic
from anthropic.types import ToolUnionParam

# Set up logging - add handlers directly to ensure logs are visible
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.propagate = True  # Also propagate to root logger

# Add handlers if they don't exist (fallback in case root logger isn't configured)
if not logger.handlers:
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('[%(asctime)s - %(name)s - %(levelname)s - %(filename)s - %(lineno)d] %(message)s')
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)


def remove_markdown_from_code(text: str) -> str:
    """
    Remove markdown code blocks from text.
    
    Handles the format: text ```[language]
    code
    ```
    
    Args:
        text: The text that may contain markdown code blocks
    
    Returns:
        Clean code without markdown formatting
    """
    text = text.strip()
    
    # Find the opening markdown code block (```python, ```py, ```, etc.)
    # and remove everything before it
    opening_patterns = ["```python", "```py", "```"]
    for pattern in opening_patterns:
        idx = text.find(pattern)
        if idx >= 0:
            # Remove everything before the opening ```
            text = text[idx + len(pattern):].strip()
            # If there's a newline right after, remove it
            if text.startswith("\n"):
                text = text[1:]
            break
    
    # Remove closing markdown code block (```) and everything after it
    lines = text.split("\n")
    # Find the last occurrence of ``` on its own line
    last_code_block_line = -1
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].strip() == "```":
            last_code_block_line = i
            break
    
    if last_code_block_line >= 0:
        # Remove the ``` line and everything after it
        text = "\n".join(lines[:last_code_block_line]).strip()
    elif text.endswith("```"):
        # Fallback: if ``` is at the very end without newline
        text = text[:-3].strip()
    
    return text.strip()

# Get the base directory
BASEDIR = Path(__file__).parent.parent.resolve()
CODE_DIR = BASEDIR / "data" / "code"
OUTPUT_DIR = BASEDIR / "output"

# Ensure output directory exists
OUTPUT_DIR.mkdir(exist_ok=True)

import os, dotenv

dotenv.load_dotenv(override=True)
LLM_MODEL = os.getenv("LLM_MODEL_LARGE")

read_code_and_optimize_description: ToolUnionParam = {
    "name": "read_code_and_optimize",
    "description": "Tool that reads a code file and implements hyperparameter tuning loop for the specified parameters. Use the parameters list from the read_paper tool output.",
    "input_schema": {
        "type": "object",
        "properties": {
            "code_file_name": {
                "type": "string",
                "description": "The name of the code file to read (without .py extension)",
            },
            "parameters": {
                "type": "string",
                "description": "The parameters to tune (should be a string representation of the parameters list from read_paper tool output)",
            }
        },
        "required": ["code_file_name", "parameters"],
    },
}


def read_code_and_optimize_tool(code_file_name: str, parameters: str) -> dict:
    """
    Tool that reads a code file and generates a hyperparameter tuning script.
    
    Args:
        code_file_name: The name of the code file (without .py extension)
        parameters: JSON string or comma-separated list of parameters to tune
    
    Returns:
        A dictionary with the output file path and status
    """
    # Construct the code file path
    code_path = CODE_DIR / f"{code_file_name}.py"
    
    if not code_path.exists():
        return {
            "status": "error",
            "message": f"Code file {code_path} not found.",
            "output_file": None
        }
    
    # Read the original code
    with open(code_path, "r") as f:
        original_code = f.read()
    
    # Parse parameters if provided as JSON string
    params_list = []
    if parameters:
        try:
            # Try parsing as JSON first
            if parameters.strip().startswith("["):
                params_list = json.loads(parameters)
            elif parameters.strip().startswith("{"):
                params_dict = json.loads(parameters)
                # Handle both direct list and nested "parameters" key
                if isinstance(params_dict, list):
                    params_list = params_dict
                elif "parameters" in params_dict:
                    params_list = params_dict["parameters"]
                else:
                    params_list = list(params_dict.values())
            else:
                # Try to parse as comma-separated string
                params_list = [p.strip().strip('"\'') for p in parameters.split(",") if p.strip()]
        except (json.JSONDecodeError, AttributeError, TypeError):
            # If parsing fails, try to extract from the explanation or use default
            if parameters:
                # Try to extract parameter names from the string
                import re
                # Look for common parameter patterns
                common_params = [
                    "dropout", "learning_rate", "hidden_size", "num_layers", 
                    "batch_size", "weight_decay", "num_attention_heads",
                    "max_position_embeddings", "hidden_dropout_prob",
                    "num_hidden_layers", "intermediate_ff_size_factor"
                ]
                params_list = [p for p in common_params if p.lower() in parameters.lower()]
    
    # If no parameters found, use defaults based on common hyperparameters
    if not params_list:
        params_list = ["hidden_dropout_prob", "learning_rate", "weight_decay"]
    
    # Create the prompt for the LLM to generate hyperparameter tuning code
    prompt = f"""You are a machine learning engineer. Given the following model code and a list of hyperparameters to tune, generate a complete Python script that:

1. Imports the original model from the data.code module using: `from data.code import {code_file_name}`
   - The script will be saved in the output/ directory
   - The data/code/ directory is at the same level as output/ (both are children of the project root)
   - Use the import statement: `from data.code import {code_file_name}`
   - This will import all classes and functions from {code_file_name}.py
2. Implements a hyperparameter tuning loop using Optuna (preferred) or a grid search approach
3. Includes a training function that can be called with different hyperparameter values
4. Implements proper evaluation and tracks the best hyperparameters
5. Saves the best model configuration

The hyperparameters to tune are: {', '.join(params_list) if params_list else 'common hyperparameters like dropout, learning_rate, etc.'}

Original code file: {code_file_name}.py
Original code:
```python
{original_code}
```

Generate a complete, runnable Python script. The script should:
- IMPORTANT: Add the project root to sys.path first, then import:
  ```python
  import sys
  from pathlib import Path
  # Add project root to path (output/ is a child of project root)
  project_root = Path(__file__).parent.parent
  sys.path.insert(0, str(project_root))
  # Now import from data.code
  from data.code import {code_file_name}
  ```
- Import necessary libraries (torch, optuna, numpy, json, etc.)
- Access model classes from the imported module (e.g., `{code_file_name}.DocFormer`, `{code_file_name}.SomeClass`, etc.)
- Define a training function that accepts hyperparameters as a dictionary
- Implement hyperparameter search using Optuna study (create_study, optimize)
- Include proper error handling and logging
- Save the best hyperparameters to a JSON file
- Include a main block that runs the optimization: `if __name__ == '__main__':`

Directory structure context:
- Project root/
  - output/ (where this script will be saved and run from)
  - data/
    - code/
      - {code_file_name}.py (the original model code)

<python_output_format>


CRITICAL: Return ONLY the raw Python code. Do NOT include:
- Markdown code blocks (no ```python or ```)
- Any explanatory text before or after the code
- Comments that are not part of the Python code itself
- Any markdown formatting

Return the Python code directly, starting with the first import statement and ending with the last line of code. The output will be saved directly to a .py file.
</python_output_format>
"""

    # Initialize Anthropic client
    client = Anthropic()
    
    try:
        message = client.messages.create(
            model=LLM_MODEL,
            max_tokens=4000,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )
        
        # Extract the response text
        response_text = ""
        for content in message.content:
            if content.type == "text":
                response_text += content.text
        
        # Log the LLM response
        logger.info(f"LLM response for code file '{code_file_name}' with parameters '{parameters[:50] if parameters else 'default'}...': {response_text[:500]}...")
        
        # Remove markdown code blocks and explanatory text
        response_text = remove_markdown_from_code(response_text)
        
        # Write the generated code to the output file
        output_path = OUTPUT_DIR / f"{code_file_name}.py"
        with open(output_path, "w") as f:
            f.write(response_text)
        
        return {
            "status": "success",
            "message": f"Hyperparameter tuning code generated successfully",
            "output_file": str(output_path),
            "parameters_tuned": params_list
        }
    
    except Exception as e:
        return {
            "status": "error",
            "message": f"Error generating code: {str(e)}",
            "output_file": None
        }
