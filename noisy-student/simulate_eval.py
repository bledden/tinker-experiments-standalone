#!/usr/bin/env python3
"""
Simulate what happens during evaluation.

The key question: is the 8% baseline caused by:
1. Bad code extraction?
2. Wrong function names?
3. Model outputs that don't compile?
4. Model outputs that compile but don't pass tests?

This script manually tests a few model outputs against MBPP tests.
"""

import json
import subprocess
import sys
from pathlib import Path


def extract_code(response: str) -> str:
    """Extract Python code from response - same as in tinker_rlvr_trainer.py"""
    if "```python" in response:
        parts = response.split("```python")
        if len(parts) > 1:
            code = parts[1].split("```")[0]
            return code.strip()

    if "```" in response:
        parts = response.split("```")
        if len(parts) > 1:
            code = parts[1]
            if code.startswith("python\n"):
                code = code[7:]
            return code.strip()

    return response.strip()


def run_code(code: str, timeout: float = 5.0) -> tuple:
    """Run code safely in subprocess."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return result.returncode == 0, result.stdout + result.stderr
    except subprocess.TimeoutExpired:
        return False, "Timeout"
    except Exception as e:
        return False, str(e)


def analyze_failure(code: str, test_code: str) -> dict:
    """Analyze why code + tests failed."""
    # Check if code compiles
    try:
        compile(code, "<string>", "exec")
        compiles = True
    except SyntaxError as e:
        return {"type": "syntax_error", "error": str(e)}

    # Check if combined code compiles
    full_code = f"{code}\n\n{test_code}"
    try:
        compile(full_code, "<string>", "exec")
    except SyntaxError as e:
        return {"type": "syntax_error_combined", "error": str(e)}

    # Run and check
    success, output = run_code(full_code)
    if success:
        return {"type": "pass"}

    # Check for common errors
    if "NameError" in output:
        # Function name mismatch
        return {"type": "name_error", "error": output[:200]}
    elif "AssertionError" in output:
        return {"type": "wrong_output", "error": output[:200]}
    elif "TypeError" in output:
        return {"type": "type_error", "error": output[:200]}
    else:
        return {"type": "other_error", "error": output[:200]}


def main():
    # Load checkpoint to get model responses
    checkpoint_path = Path("outputs/noisy_student_v2/seed_42/checkpoint.json")
    if not checkpoint_path.exists():
        print(f"Checkpoint not found at {checkpoint_path}")
        return

    with open(checkpoint_path) as f:
        data = json.load(f)

    pseudo_labeled = data.get("pseudo_labeled_data", [])

    print(f"\n{'='*70}")
    print("EVALUATION SIMULATION")
    print(f"{'='*70}")

    # Analyze each pseudo-labeled example
    stats = {
        "pass": 0,
        "syntax_error": 0,
        "name_error": 0,
        "wrong_output": 0,
        "other_error": 0,
    }

    for item in pseudo_labeled:
        task_id = item.get("task_id", "unknown")
        response = item.get("pseudo_response", "")
        test_code = item.get("test", "")

        extracted = extract_code(response)
        result = analyze_failure(extracted, test_code)

        result_type = result["type"]
        if result_type in stats:
            stats[result_type] += 1
        else:
            stats["other_error"] += 1

        print(f"\n{task_id}: {result_type}")
        if result_type != "pass":
            print(f"  Error: {result.get('error', 'N/A')[:100]}")

            # Show expected function name from test
            if test_code and "assert " in test_code:
                first_test = test_code.split("\n")[0]
                if "(" in first_test:
                    expected_func = first_test.split("assert ")[1].split("(")[0].strip()
                    print(f"  Expected function: {expected_func}")

            # Show what we extracted
            if extracted:
                # Try to find function defs
                func_defs = [line for line in extracted.split("\n") if line.strip().startswith("def ")]
                if func_defs:
                    print(f"  Extracted functions: {func_defs[:2]}")

    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    for k, v in stats.items():
        pct = 100 * v / len(pseudo_labeled) if pseudo_labeled else 0
        print(f"  {k}: {v} ({pct:.1f}%)")


if __name__ == "__main__":
    main()
