import ast
import logging
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer, util

import logging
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


# Get the base directory
BASEDIR = Path(__file__).parent.parent.resolve()

# Set up logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Initialize the embedding model (lazy loading)
_model = None


def get_embedding_model() -> SentenceTransformer:
    """Get or initialize the embedding model."""
    global _model
    if _model is None:
        logger.info("Loading sentence transformer model for embeddings...")
        _model = SentenceTransformer('all-MiniLM-L6-v2')
    return _model


def parse_target_parameters(target_parameters_str: str) -> list[str]:
    """
    Parse the target_parameters string from CSV into a list of strings.
    
    The CSV contains strings like: "['Learning rate', 'Gradient Clipping', ...]"
    """
    try:
        # Use ast.literal_eval to safely parse the string representation of a list
        parsed = ast.literal_eval(target_parameters_str)
        if isinstance(parsed, list):
            return [str(param) for param in parsed]
        else:
            logger.warning(f"Expected list, got {type(parsed)}: {parsed}")
            return []
    except (ValueError, SyntaxError) as e:
        logger.error(f"Failed to parse target_parameters: {e}")
        return []


def calculate_parameter_similarity(
    predicted_parameters: list[str],
    target_parameters: list[str],
    threshold: float = 0.8,
) -> tuple[bool, float, dict[str, Any]]:
    """
    Calculate embedding similarity between predicted and target parameters.
    
    Args:
        predicted_parameters: List of parameter names from read_paper_tool output
        target_parameters: List of target parameter names from CSV
        threshold: Minimum similarity score to pass (default 0.8)
    
    Returns:
        Tuple of (passed: bool, similarity_score: float, details: dict)
    """
    if not predicted_parameters and not target_parameters:
        # Both empty - perfect match
        return True, 1.0, {"method": "both_empty", "matches": []}
    
    if not predicted_parameters or not target_parameters:
        # One is empty - no match
        return False, 0.0, {
            "method": "one_empty",
            "predicted_count": len(predicted_parameters),
            "target_count": len(target_parameters),
        }
    
    # Get embeddings for all parameters
    model = get_embedding_model()
    
    # Normalize parameter names (strip whitespace, lowercase for comparison)
    predicted_normalized = [p.strip() for p in predicted_parameters]
    target_normalized = [t.strip() for t in target_parameters]
    
    # Generate embeddings
    predicted_embeddings = model.encode(predicted_normalized, convert_to_tensor=True)
    target_embeddings = model.encode(target_normalized, convert_to_tensor=True)
    
    # Calculate cosine similarity matrix
    # Shape: (len(predicted), len(target))
    similarity_matrix = util.pytorch_cos_sim(predicted_embeddings, target_embeddings)
    
    # Strategy: For each predicted parameter, find the best matching target parameter
    # Then calculate average similarity of best matches
    best_matches = []
    matched_target_indices = set()
    
    for pred_idx, pred_param in enumerate(predicted_normalized):
        # Find the best matching target parameter
        similarities = similarity_matrix[pred_idx].cpu().numpy()
        best_target_idx = int(np.argmax(similarities))
        best_similarity = float(similarities[best_target_idx])
        
        best_matches.append({
            "predicted": pred_param,
            "target": target_normalized[best_target_idx],
            "similarity": best_similarity,
        })
        matched_target_indices.add(best_target_idx)
    
    # Calculate overall similarity score
    # Average of best matches (considers all predicted parameters)
    avg_similarity = float(np.mean([match["similarity"] for match in best_matches]))
    
    # Also calculate coverage (how many target parameters were matched)
    coverage = len(matched_target_indices) / len(target_normalized) if target_normalized else 0.0
    
    # Use average similarity as the primary score
    similarity_score = avg_similarity
    
    # Determine if it passes based on similarity threshold
    passed = similarity_score >= threshold
    
    details = {
        "method": "embedding_similarity",
        "avg_similarity": avg_similarity,
        "coverage": coverage,
        "similarity_score": similarity_score,
        "threshold": threshold,
        "predicted_count": len(predicted_normalized),
        "target_count": len(target_normalized),
        "matches": best_matches,
    }
    
    logger.info(
        f"Similarity calculation: avg_similarity={avg_similarity:.3f}, coverage={coverage:.3f}, "
        f"similarity_score={similarity_score:.3f}, passed={passed}"
    )
    
    return passed, similarity_score, details


def judge_read_paper_parameters(
    tool_output: dict[str, Any],
    target_parameters_str: str,
    threshold: float = 0.8,
) -> tuple[bool, float, dict[str, Any]]:
    """
    Judge the output from read_paper_tool against target parameters from CSV.
    
    Args:
        tool_output: Output dictionary from read_paper_tool with 'parameters' and 'explanation' keys
        target_parameters_str: String representation of target parameters list from CSV
        threshold: Minimum similarity score to pass (default 0.8)
    
    Returns:
        Tuple of (passed: bool, similarity_score: float, details: dict)
    """
    # Extract predicted parameters from tool output
    predicted_parameters = tool_output.get("parameters", [])
    if not isinstance(predicted_parameters, list):
        logger.warning(f"Expected list for parameters, got {type(predicted_parameters)}")
        predicted_parameters = []
    
    # Parse target parameters from CSV string
    target_parameters = parse_target_parameters(target_parameters_str)
    
    # Calculate similarity
    return calculate_parameter_similarity(
        predicted_parameters=predicted_parameters,
        target_parameters=target_parameters,
        threshold=threshold,
    )


# For testing purposes
if __name__ == "__main__":
    # Test with example data
    test_output = {
        "parameters": ["Learning rate", "Drop out", "BatchSize"],
        "explanation": "These parameters help prevent overfitting",
    }
    
    test_target = "['LearningRate', 'Gradient Clipping', 'Weight decay', 'Dropout', 'Batch size']"
    
    passed, score, details = judge_read_paper_parameters(
        tool_output=test_output,
        target_parameters_str=test_target,
        threshold=0.6,
    )
    
    print(f"Passed: {passed}")
    print(f"Score: {score:.3f}")
    print(f"Details: {details}")

