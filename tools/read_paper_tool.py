import base64
import json
import logging
import os
from pathlib import Path

import fitz  # PyMuPDF
from anthropic import Anthropic
from anthropic.types import ToolUnionParam
from pydantic import BaseModel, Field

# Get the base directory
BASEDIR = Path(__file__).parent.parent.resolve()
PAPERS_DIR = BASEDIR / "data" / "papers"
import dotenv

dotenv.load_dotenv(override=True)
LLM_MODEL = os.getenv("LLM_MODEL_LARGE")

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

class ReadPaperToolResult(BaseModel):
    """Pydantic model for structured output from the LLM."""
    parameters: list[str] = Field(description="List of parameter names (as strings) that should be tuned")
    explanation: str = Field(description="Brief explanation of why these parameters are relevant to the question")


read_paper_tool_description: ToolUnionParam = {
    "name": "read_paper",
    "description": "Tool that reads a paper PDF and identifies parameters to tune based on the question. The question parameter should be extracted from the user's question in the prompt.",
    "input_schema": {
        "type": "object",
        "properties": {
            "paper_name": {
                "type": "string",
                "description": "The name of the paper to read, this is the filename of the paper without .pdf extension",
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
    logger.info(f"read_paper_tool called with paper_name='{paper_name}', question='{question}'")
    
    # Construct the PDF file path
    pdf_path = PAPERS_DIR / f"{paper_name}.pdf"
    
    if not pdf_path.exists():
        return {
            "parameters": [],
            "explanation": f"Error: Paper file {pdf_path} not found."
        }
    
    # Convert PDF pages to images
    try:
        pdf_document = fitz.open(pdf_path)
        pdf_images = []
        
        # Convert each page to PNG image
        for page_num in range(len(pdf_document)):
            page = pdf_document[page_num]
            # Render page to image (pixmap) with 2x zoom for better quality
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            # Convert to PNG bytes
            img_bytes = pix.tobytes("png")
            # Encode to base64
            img_base64 = base64.b64encode(img_bytes).decode("utf-8")
            pdf_images.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": img_base64,
                },
            })
        
        pdf_document.close()
        
        if not pdf_images:
            return {
                "parameters": [],
                "explanation": f"Error: Could not convert PDF pages to images."
            }
    except Exception as e:
        return {
            "parameters": [],
            "explanation": f"Error converting PDF to images: {str(e)}"
        }
    
    # Create the prompt for the LLM
    schema = ReadPaperToolResult.model_json_schema()
    prompt = f"""You are analyzing a research paper to identify hyperparameters that should be tuned to address the following question:

Question: {question}

Please read through the paper carefully and identify the key hyperparameters or parameters that should be tuned to address this question. Focus on parameters that relate to preventing overfitting, regularization, or other relevant aspects mentioned in the question.

Return ONLY valid JSON matching this schema:
{json.dumps(schema, indent=2)}

Do not include any markdown formatting or explanations."""

    # Build content array with text prompt first, followed by all page images
    content = [{"type": "text", "text": prompt}] + pdf_images
    
    # Initialize the Anthropic client
    client = Anthropic()
    
    # Make the API call
    try:
        logger.info(f"Sending request to Anthropic API for paper '{paper_name}'")
        response = client.messages.create(
            model=LLM_MODEL,
            max_tokens=2000,
            messages=[
                {"role": "user", "content": content}
            ]
        )
        # TODO: set up the client request to use structured output format from pydantic instead of relying on prompting
        
        # Extract the text content from the response
        response_text = ""
        for content_block in response.content:
            if content_block.type == "text":
                response_text += content_block.text
        
        # Log the raw response
        logger.info(f"LLM response for paper '{paper_name}' with question '{question}': {response_text}")
        
        # Extract JSON from response, handling various formats
        def extract_json_from_text(text: str) -> str:
            """Extract JSON content from text, handling markdown blocks and extra text."""
            text = text.strip()
            
            # Strategy 1: Remove markdown code blocks if present
            if text.startswith("```"):
                # Find the end of the opening markdown block (could be ```json, ```, etc.)
                first_newline = text.find("\n")
                if first_newline != -1:
                    text = text[first_newline + 1:]
            if text.endswith("```"):
                text = text[:-3].strip()
            
            # Strategy 2: Find JSON object boundaries by looking for first { and last }
            # This handles cases where there's extra text before/after the JSON
            first_brace = text.find("{")
            last_brace = text.rfind("}")
            
            if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
                text = text[first_brace:last_brace + 1]
            
            return text.strip()
        
        # Extract JSON content
        json_text = extract_json_from_text(response_text)
        
        # Parse the JSON response and validate with Pydantic model
        try:
            json_data = json.loads(json_text)
            result = ReadPaperToolResult(**json_data)
        except (json.JSONDecodeError, Exception) as parse_error:
            logger.error(f"Failed to parse JSON response: {parse_error}")
            logger.error(f"Extracted JSON text: {json_text[:500]}")
            logger.error(f"Original response text: {response_text[:500]}")
            return {
                "parameters": [],
                "explanation": f"Could not parse JSON response. Error: {str(parse_error)}. Response: {json_text[:200]}...",
            }
        
        # Log the parsed result
        logger.info(f"Parsed result: parameters={result.parameters}, explanation={result.explanation[:100]}...")
        
        # Return as dictionary (maintaining compatibility with existing code)
        return {
            "parameters": result.parameters,
            "explanation": result.explanation,
        }
    
    except Exception as e:
        logger.error(f"Error calling LLM: {str(e)}")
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

