import base64
import json
from pathlib import Path
from typing import TypedDict

from anthropic import Anthropic
from anthropic.types import MessageParam, ToolUnionParam

# Get the base directory
BASEDIR = Path(__file__).parent.parent.resolve()
PAPERS_DIR = BASEDIR / "data" / "papers"
import os, dotenv

dotenv.load_dotenv(override=True)
LLM_MODEL = os.getenv("LLM_MODEL_LARGE")

class ReadPaperToolResult(TypedDict):
    parameters: list[str]
    explanation: str


read_paper_tool_description: ToolUnionParam = {
    "name": "read_paper",
    "description": "Tool that reads a paper PDF and identifies parameters to tune based on the question. The question parameter should be extracted from the user's question in the prompt.",
    "input_schema": {
        "type": "object",
        "properties": {
            "paper_name": {
                "type": "string",
                "description": "The name of the paper to read (e.g., 'docformer', 'lilt')",
            },
            "question": {
                "type": "string",
                "description": "The question that guides what parameters to identify (extract from the user's question in the prompt)",
            }
        },
        "required": ["paper_name", "question"],
    },
}

def read_paper_tool(paper_name: str, question: str) -> ReadPaperToolResult:
    """
    Tool that reads a paper PDF and identifies parameters to tune based on the question.
    
    Args:
        paper_name: The name of the paper (without .pdf extension)
        question: The question that guides what parameters to identify
    
    Returns:
        A dictionary with:
        - parameters: List of parameter names to tune
        - explanation: Explanation of why these parameters are relevant
    """
    # Construct the PDF file path
    pdf_path = PAPERS_DIR / f"{paper_name}.pdf"
    
    if not pdf_path.exists():
        return {
            "parameters": [],
            "explanation": f"Error: Paper file {pdf_path} not found."
        }
    
    # Read and encode the PDF as base64
    with open(pdf_path, "rb") as pdf_file:
        pdf_data = pdf_file.read()
        pdf_base64 = base64.b64encode(pdf_data).decode("utf-8")
    
    # Create the prompt for the LLM
    prompt = f"""You are analyzing a research paper to identify hyperparameters that should be tuned to address the following question:

Question: {question}

Please read through the paper carefully and identify the key hyperparameters or parameters that should be tuned to address this question. Focus on parameters that relate to preventing overfitting, regularization, or other relevant aspects mentioned in the question.

Provide your response as a JSON object with:
1. "parameters": A list of parameter names (as strings) that should be tuned
2. "explanation": A brief explanation of why these parameters are relevant to the question

Format your response as valid JSON only, without any markdown formatting or code blocks."""

    # Initialize Anthropic client
    client = Anthropic()
    
    # Send the message with the PDF
    try:
        message = client.messages.create(
            model=LLM_MODEL,  # Using a model that supports vision/PDFs
            max_tokens=2000,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": pdf_base64,
                            },
                        },
                        {
                            "type": "text",
                            "text": prompt,
                        },
                    ],
                }
            ],
        )
        
        # Extract the response text
        response_text = ""
        for content in message.content:
            if content.type == "text":
                response_text += content.text
        
        # Try to parse JSON from the response
        # Remove markdown code blocks if present
        response_text = response_text.strip()
        if response_text.startswith("```"):
            # Extract JSON from code block
            lines = response_text.split("\n")
            json_lines = []
            in_json = False
            for line in lines:
                if line.strip().startswith("```"):
                    if "json" in line.lower():
                        in_json = True
                    elif in_json:
                        break
                    continue
                if in_json:
                    json_lines.append(line)
            response_text = "\n".join(json_lines)
        elif response_text.startswith("```json"):
            response_text = response_text[7:].strip()
            if response_text.endswith("```"):
                response_text = response_text[:-3].strip()
        
        # Parse the JSON response
        try:
            result = json.loads(response_text)
            return {
                "parameters": result.get("parameters", []),
                "explanation": result.get("explanation", "No explanation provided."),
            }
        except json.JSONDecodeError:
            # If JSON parsing fails, try to extract parameters from text
            # This is a fallback - ideally the LLM should return JSON
            return {
                "parameters": [],
                "explanation": f"Could not parse JSON response. LLM response: {response_text}",
            }
    
    except Exception as e:
        return {
            "parameters": [],
            "explanation": f"Error calling LLM: {str(e)}",
        }


# For testing purposes
if __name__ == "__main__":
    result = read_paper_tool(
        paper_name="docformer",
        question="What parameters should be tuned to prevent overfitting?"
    )
    print(result)

