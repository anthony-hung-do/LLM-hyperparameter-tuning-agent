from anthropic.types import ToolUnionParam

read_code_and_optimize_description: ToolUnionParam = {
    "name": "read_code_and_optimize",
    "description": "Tool that reads a code file and implements hyperparameter tuning loop for the specified parameters. Use the parameters list from the read_paper tool output.",
    "input_schema": {
        "type": "object",
        "properties": {
            "code_file_name": {
                "type": "string",
                "description": "The name of the code file to read (e.g., 'docformer', 'lilt')",
            },
            "parameters": {
                "type": "string",
                "description": "The parameters to tune (should be a string representation of the parameters list from read_paper tool output)",
            }
        },
        "required": ["code_file_name"],
    },
}

def read_code_and_optimize_tool(code_file_name: str, parameters: str = "") -> str:
    print(f"code_file_name: {code_file_name}, parameters: {parameters}")
    return "Code optimized"