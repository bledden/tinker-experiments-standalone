#!/usr/bin/env python3
"""
Debug the test format to understand why evaluation is failing.

Load some MBPP test data and check what format the tests expect vs what the model outputs.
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


def main():
    # Load MBPP test set
    try:
        from datasets import load_dataset
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        print(f"Loaded {len(ds)} MBPP test problems")
    except Exception as e:
        print(f"Failed to load MBPP: {e}")
        return

    # Load checkpoint to get model responses (if any)
    checkpoint_path = Path("outputs/noisy_student_v2/seed_42/checkpoint.json")
    pseudo_labeled = {}
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            data = json.load(f)
            for item in data.get("pseudo_labeled_data", []):
                pseudo_labeled[item["task_id"]] = item

    print(f"\n{'='*70}")
    print("MBPP TEST SET FORMAT ANALYSIS")
    print(f"{'='*70}\n")

    # Analyze first 5 test problems
    for i, item in enumerate(ds):
        if i >= 5:
            break

        task_id = f"mbpp_{item['task_id']}"
        prompt = item["prompt"]
        test_code = "\n".join(item["test_list"])
        solution = item["code"]

        print(f"\n{'='*70}")
        print(f"Task {i+1}: {task_id}")
        print(f"{'='*70}")

        print(f"\nPrompt:\n  {prompt}")

        print(f"\nTest code:\n  {test_code}")

        # Extract function name from tests
        test_first = item["test_list"][0] if item["test_list"] else ""
        func_match = None
        if "assert " in test_first:
            # Try to extract function name
            after_assert = test_first.split("assert ")[1]
            if "(" in after_assert:
                func_match = after_assert.split("(")[0].strip()
                print(f"\nExpected function name: {func_match}")

        print(f"\nCanonical solution (first 300 chars):\n{solution[:300]}")

        # Check if we have a pseudo-labeled response for this
        if task_id in pseudo_labeled:
            pseudo = pseudo_labeled[task_id]
            print(f"\n[PSEUDO-LABELED] Response (first 300 chars):")
            print(pseudo.get("pseudo_response", "")[:300])

        # Test the canonical solution
        print(f"\n--- Testing canonical solution ---")
        full_code = f"{solution}\n\n{test_code}"
        success, output = run_code(full_code)
        print(f"Result: {'PASS' if success else 'FAIL'}")
        if not success:
            print(f"Error: {output[:200]}")


if __name__ == "__main__":
    main()
