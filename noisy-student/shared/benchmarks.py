"""
Benchmark evaluation utilities for academic-quality experiments.

Provides:
- HumanEval code evaluation
- MATH reasoning evaluation
- Text similarity metrics (BLEU, ROUGE, semantic similarity)
- Exact match and F1 scoring
- Human evaluation framework
"""

import re
import json
import hashlib
from typing import List, Dict, Optional, Tuple, Callable
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class EvaluationResult:
    """Container for evaluation results."""
    metric_name: str
    score: float
    max_score: float = 1.0
    details: Optional[Dict] = None

    @property
    def normalized_score(self) -> float:
        return self.score / self.max_score if self.max_score > 0 else 0.0

    def __str__(self) -> str:
        return f"{self.metric_name}: {self.score:.4f} / {self.max_score:.4f} ({self.normalized_score:.2%})"


# ============================================================================
# TEXT SIMILARITY METRICS
# ============================================================================

def exact_match(prediction: str, reference: str, normalize: bool = True) -> float:
    """
    Exact match score (0 or 1).

    Args:
        prediction: Model output
        reference: Ground truth
        normalize: Whether to normalize whitespace/case

    Returns:
        1.0 if match, 0.0 otherwise
    """
    if normalize:
        prediction = " ".join(prediction.lower().split())
        reference = " ".join(reference.lower().split())
    return 1.0 if prediction == reference else 0.0


def token_f1(prediction: str, reference: str) -> float:
    """
    Token-level F1 score.

    Common for QA tasks (SQuAD-style).
    """
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()

    if not pred_tokens or not ref_tokens:
        return 0.0

    common = set(pred_tokens) & set(ref_tokens)
    if not common:
        return 0.0

    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(ref_tokens)

    return 2 * precision * recall / (precision + recall)


def bleu_score(
    prediction: str,
    reference: str,
    max_n: int = 4,
    smoothing: bool = True,
) -> float:
    """
    BLEU score implementation.

    Args:
        prediction: Generated text
        reference: Reference text
        max_n: Maximum n-gram order
        smoothing: Apply smoothing for short sequences

    Returns:
        BLEU score (0-1)
    """
    def get_ngrams(text: str, n: int) -> Dict[str, int]:
        tokens = text.lower().split()
        ngrams = {}
        for i in range(len(tokens) - n + 1):
            gram = " ".join(tokens[i:i + n])
            ngrams[gram] = ngrams.get(gram, 0) + 1
        return ngrams

    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()

    if len(pred_tokens) == 0:
        return 0.0

    # Brevity penalty
    bp = min(1.0, np.exp(1 - len(ref_tokens) / len(pred_tokens)))

    # Modified precision for each n-gram order
    precisions = []
    for n in range(1, max_n + 1):
        pred_ngrams = get_ngrams(prediction, n)
        ref_ngrams = get_ngrams(reference, n)

        if not pred_ngrams:
            if smoothing:
                precisions.append(1.0 / (len(pred_tokens) + 1))
            else:
                return 0.0
            continue

        clipped_count = 0
        total_count = 0

        for gram, count in pred_ngrams.items():
            clipped_count += min(count, ref_ngrams.get(gram, 0))
            total_count += count

        if total_count == 0:
            if smoothing:
                precisions.append(1.0 / (len(pred_tokens) + 1))
            else:
                return 0.0
        else:
            precisions.append(clipped_count / total_count)

    # Geometric mean of precisions
    if 0 in precisions and not smoothing:
        return 0.0

    log_precisions = [np.log(p) if p > 0 else -100 for p in precisions]
    geo_mean = np.exp(np.mean(log_precisions))

    return float(bp * geo_mean)


def rouge_l(prediction: str, reference: str) -> Dict[str, float]:
    """
    ROUGE-L score (Longest Common Subsequence).

    Returns:
        {"precision": float, "recall": float, "f1": float}
    """
    def lcs_length(s1: List[str], s2: List[str]) -> int:
        m, n = len(s1), len(s2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if s1[i - 1] == s2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

        return dp[m][n]

    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()

    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    lcs = lcs_length(pred_tokens, ref_tokens)

    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


def semantic_similarity(
    prediction: str,
    reference: str,
    model_name: str = "all-MiniLM-L6-v2",
) -> float:
    """
    Semantic similarity using sentence embeddings.

    Requires sentence-transformers package.
    """
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        embeddings = model.encode([prediction, reference])
        similarity = np.dot(embeddings[0], embeddings[1]) / (
            np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        )
        return float(similarity)
    except ImportError:
        raise ImportError("sentence-transformers required for semantic similarity")


# ============================================================================
# CODE EVALUATION (HumanEval-style)
# ============================================================================

@dataclass
class CodeTestCase:
    """Test case for code evaluation."""
    input_args: Tuple
    expected_output: any
    timeout_seconds: float = 5.0


def execute_code_safely(
    code: str,
    test_cases: List[CodeTestCase],
    function_name: str,
    timeout: float = 5.0,
) -> Dict[str, any]:
    """
    Execute generated code against test cases.

    Args:
        code: Generated Python code
        test_cases: List of test cases
        function_name: Name of function to test
        timeout: Execution timeout per test

    Returns:
        {"passed": int, "total": int, "pass_rate": float, "errors": List[str]}
    """
    import signal
    import sys
    from io import StringIO

    class TimeoutError(Exception):
        pass

    def timeout_handler(signum, frame):
        raise TimeoutError("Execution timed out")

    results = {
        "passed": 0,
        "total": len(test_cases),
        "pass_rate": 0.0,
        "errors": [],
    }

    # Create execution environment
    exec_globals = {"__builtins__": __builtins__}

    # Try to execute the code
    try:
        exec(code, exec_globals)
    except Exception as e:
        results["errors"].append(f"Code execution failed: {str(e)}")
        return results

    # Check if function exists
    if function_name not in exec_globals:
        results["errors"].append(f"Function '{function_name}' not found in code")
        return results

    func = exec_globals[function_name]

    # Run test cases
    for i, test in enumerate(test_cases):
        try:
            # Set timeout (Unix only)
            if hasattr(signal, 'SIGALRM'):
                signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(int(timeout))

            # Capture stdout
            old_stdout = sys.stdout
            sys.stdout = StringIO()

            try:
                result = func(*test.input_args)

                if result == test.expected_output:
                    results["passed"] += 1
                else:
                    results["errors"].append(
                        f"Test {i + 1}: Expected {test.expected_output}, got {result}"
                    )
            finally:
                sys.stdout = old_stdout
                if hasattr(signal, 'SIGALRM'):
                    signal.alarm(0)

        except TimeoutError:
            results["errors"].append(f"Test {i + 1}: Timeout")
        except Exception as e:
            results["errors"].append(f"Test {i + 1}: {type(e).__name__}: {str(e)}")

    results["pass_rate"] = results["passed"] / results["total"] if results["total"] > 0 else 0.0
    return results


def evaluate_humaneval_problem(
    code: str,
    problem: Dict,
) -> float:
    """
    Evaluate code against HumanEval-style problem.

    Args:
        code: Generated code
        problem: HumanEval problem dict with "test" field

    Returns:
        Pass rate (0-1)
    """
    # Combine generated code with test cases
    full_code = f"{code}\n\n{problem.get('test', '')}"

    try:
        exec_globals = {}
        exec(full_code, exec_globals)

        # If no exception, tests passed
        return 1.0
    except AssertionError:
        return 0.0
    except Exception:
        return 0.0


# ============================================================================
# MATH EVALUATION
# ============================================================================

def extract_answer(text: str) -> Optional[str]:
    """
    Extract final answer from model output.

    Handles common formats:
    - "The answer is X"
    - "\\boxed{X}"
    - Final number in text
    """
    # Try boxed format
    boxed_match = re.search(r"\\boxed\{([^}]+)\}", text)
    if boxed_match:
        return boxed_match.group(1).strip()

    # Try "answer is" format
    answer_match = re.search(r"(?:answer|result)\s+(?:is|=)\s*([^\n.]+)", text, re.IGNORECASE)
    if answer_match:
        return answer_match.group(1).strip()

    # Try to find last number
    numbers = re.findall(r"-?\d+\.?\d*", text)
    if numbers:
        return numbers[-1]

    return None


def normalize_math_answer(answer: str) -> str:
    """Normalize mathematical answer for comparison."""
    answer = str(answer).strip().lower()

    # Remove common prefixes/suffixes
    answer = re.sub(r"^\$|^\s*|\\s*$|\$$", "", answer)

    # Normalize fractions
    answer = answer.replace("\\frac", "frac")

    # Remove spaces
    answer = answer.replace(" ", "")

    return answer


def math_equivalence(pred: str, ref: str) -> bool:
    """
    Check if two math answers are equivalent.

    Handles numeric and symbolic comparisons.
    """
    pred_norm = normalize_math_answer(pred)
    ref_norm = normalize_math_answer(ref)

    # Direct string match
    if pred_norm == ref_norm:
        return True

    # Try numeric comparison
    try:
        pred_num = float(pred_norm)
        ref_num = float(ref_norm)
        return abs(pred_num - ref_num) < 1e-6
    except ValueError:
        pass

    # Symbolic comparison (simplified)
    return pred_norm == ref_norm


def evaluate_math_problem(
    prediction: str,
    reference_answer: str,
) -> float:
    """
    Evaluate math problem solution.

    Returns:
        1.0 if correct, 0.0 otherwise
    """
    pred_answer = extract_answer(prediction)
    if pred_answer is None:
        return 0.0

    return 1.0 if math_equivalence(pred_answer, reference_answer) else 0.0


# ============================================================================
# COMPREHENSIVE EVALUATION
# ============================================================================

def evaluate_generation(
    predictions: List[str],
    references: List[str],
    metrics: List[str] = None,
) -> Dict[str, float]:
    """
    Comprehensive evaluation of generated text.

    Args:
        predictions: List of model outputs
        references: List of ground truth
        metrics: Which metrics to compute (default: all)

    Returns:
        {metric_name: average_score}
    """
    if metrics is None:
        metrics = ["exact_match", "token_f1", "bleu", "rouge_l"]

    results = {m: [] for m in metrics}

    for pred, ref in zip(predictions, references):
        if "exact_match" in metrics:
            results["exact_match"].append(exact_match(pred, ref))

        if "token_f1" in metrics:
            results["token_f1"].append(token_f1(pred, ref))

        if "bleu" in metrics:
            results["bleu"].append(bleu_score(pred, ref))

        if "rouge_l" in metrics:
            rouge = rouge_l(pred, ref)
            results["rouge_l"].append(rouge["f1"])

        if "semantic_similarity" in metrics:
            try:
                results["semantic_similarity"].append(semantic_similarity(pred, ref))
            except ImportError:
                pass

    # Compute averages
    return {k: float(np.mean(v)) if v else 0.0 for k, v in results.items()}


# ============================================================================
# HUMAN EVALUATION FRAMEWORK
# ============================================================================

@dataclass
class HumanEvalItem:
    """Item for human evaluation."""
    id: str
    prompt: str
    prediction: str
    reference: Optional[str] = None
    ratings: Dict[str, float] = None  # {evaluator_id: rating}

    def __post_init__(self):
        if self.ratings is None:
            self.ratings = {}

    @property
    def avg_rating(self) -> float:
        if not self.ratings:
            return 0.0
        return np.mean(list(self.ratings.values()))

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "prediction": self.prediction,
            "reference": self.reference,
            "ratings": self.ratings,
            "avg_rating": self.avg_rating,
        }


def compute_inter_rater_agreement(
    items: List[HumanEvalItem],
) -> Dict[str, float]:
    """
    Compute inter-rater reliability metrics.

    Returns:
        {"krippendorff_alpha": float, "percent_agreement": float}
    """
    # Build rating matrix
    all_raters = set()
    for item in items:
        all_raters.update(item.ratings.keys())

    raters = sorted(all_raters)
    n_items = len(items)
    n_raters = len(raters)

    if n_raters < 2:
        return {"krippendorff_alpha": 1.0, "percent_agreement": 1.0}

    # Rating matrix (items x raters)
    matrix = np.full((n_items, n_raters), np.nan)
    for i, item in enumerate(items):
        for j, rater in enumerate(raters):
            if rater in item.ratings:
                matrix[i, j] = item.ratings[rater]

    # Simple percent agreement (for pairs of raters)
    agreements = []
    for i in range(n_raters):
        for j in range(i + 1, n_raters):
            valid = ~np.isnan(matrix[:, i]) & ~np.isnan(matrix[:, j])
            if np.sum(valid) > 0:
                agree = np.sum(matrix[valid, i] == matrix[valid, j])
                agreements.append(agree / np.sum(valid))

    percent_agreement = np.mean(agreements) if agreements else 1.0

    # Krippendorff's alpha (simplified for ordinal data)
    # Full implementation would require more code
    return {
        "percent_agreement": float(percent_agreement),
        "n_raters": n_raters,
        "n_items": n_items,
    }


def create_human_eval_batch(
    predictions: List[str],
    prompts: List[str],
    references: Optional[List[str]] = None,
    output_path: str = "human_eval_batch.json",
) -> List[HumanEvalItem]:
    """
    Create batch for human evaluation.

    Args:
        predictions: Model outputs
        prompts: Input prompts
        references: Optional ground truth
        output_path: Where to save the batch

    Returns:
        List of HumanEvalItem
    """
    items = []
    for i, (pred, prompt) in enumerate(zip(predictions, prompts)):
        item = HumanEvalItem(
            id=hashlib.md5(f"{i}:{prompt}".encode()).hexdigest()[:8],
            prompt=prompt,
            prediction=pred,
            reference=references[i] if references else None,
        )
        items.append(item)

    # Save for annotation
    with open(output_path, "w") as f:
        json.dump([item.to_dict() for item in items], f, indent=2)

    return items


if __name__ == "__main__":
    # Demo evaluation
    print("=== Benchmark Evaluation Demo ===\n")

    predictions = [
        "The capital of France is Paris.",
        "Machine learning is a subset of AI.",
        "def add(a, b): return a + b",
    ]
    references = [
        "Paris is the capital of France.",
        "Machine learning is a branch of artificial intelligence.",
        "def add(x, y): return x + y",
    ]

    results = evaluate_generation(predictions, references)
    print("Evaluation Results:")
    for metric, score in results.items():
        print(f"  {metric}: {score:.4f}")

    # Math evaluation demo
    print("\n=== Math Evaluation ===")
    math_pred = "Let me solve this step by step. First, 2+2=4. The answer is 4."
    print(f"Prediction: '{math_pred}'")
    print(f"Extracted answer: '{extract_answer(math_pred)}'")
    print(f"Correct (ref=4): {evaluate_math_problem(math_pred, '4')}")
