#!/usr/bin/env python3
"""
Debug script to analyze why code evaluation showed only 8% baseline.

Reads the saved checkpoint with pseudo-labeled data and:
1. Tests the _extract_code function on actual model outputs
2. Runs the extracted code against test cases
3. Identifies specific failure modes
"""

import json
import subprocess
import sys
from pathlib import Path


def extract_code(response: str) -> str:
    """Extract Python code from response - same as in tinker_rlvr_trainer.py"""
    # Handle markdown code blocks
    if "```python" in response:
        parts = response.split("```python")
        if len(parts) > 1:
            code = parts[1].split("```")[0]
            return code.strip()

    if "```" in response:
        parts = response.split("```")
        if len(parts) > 1:
            code = parts[1]
            # Remove language identifier if present
            if code.startswith("python\n"):
                code = code[7:]
            return code.strip()

    # Assume entire response is code
    return response.strip()


def run_code_in_subprocess(code: str, timeout: float = 5.0) -> tuple:
    """Run code safely in subprocess."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        success = result.returncode == 0
        output = result.stdout if success else result.stderr
        return success, output
    except subprocess.TimeoutExpired:
        return False, "Timeout"
    except Exception as e:
        return False, str(e)


def analyze_extraction(response: str) -> dict:
    """Analyze what the extraction function does with a response."""
    extracted = extract_code(response)

    # Count code blocks
    python_blocks = response.count("```python")
    generic_blocks = response.count("```") - python_blocks * 2  # Each python block has 2 backticks
    js_blocks = response.count("```javascript")
    java_blocks = response.count("```java")

    # Check for multi-language
    is_multi_language = (js_blocks > 0) or (java_blocks > 0) or (response.count("```cpp") > 0)

    # Check if truncated
    is_truncated = response.endswith("...") or extracted.endswith("...")
    if not response.rstrip().endswith("```") and python_blocks > 0:
        # Response doesn't end with closing backticks
        is_truncated = True

    return {
        "extracted_length": len(extracted),
        "python_blocks": python_blocks,
        "js_blocks": js_blocks,
        "java_blocks": java_blocks,
        "is_multi_language": is_multi_language,
        "is_truncated": is_truncated,
        "has_main_guard": "if __name__" in extracted,
        "has_test_code": "# Test" in extracted or "# Example" in extracted,
    }


def main():
    # Load checkpoint
    checkpoint_path = Path("outputs/noisy_student_v2/seed_42/checkpoint.json")

    if not checkpoint_path.exists():
        print(f"Checkpoint not found at {checkpoint_path}")
        return

    with open(checkpoint_path) as f:
        data = json.load(f)

    pseudo_labeled = data.get("pseudo_labeled_data", [])
    print(f"\n{'='*70}")
    print(f"ANALYZING CODE EVALUATION ISSUES")
    print(f"{'='*70}")
    print(f"Total pseudo-labeled examples: {len(pseudo_labeled)}")
    print()

    # Track statistics
    stats = {
        "total": len(pseudo_labeled),
        "multi_language": 0,
        "truncated": 0,
        "extraction_passed": 0,
        "execution_passed": 0,
        "failures": [],
    }

    for i, item in enumerate(pseudo_labeled):
        task_id = item.get("task_id", f"task_{i}")
        prompt = item.get("prompt", "")
        response = item.get("pseudo_response", "")
        test_code = item.get("test", "")
        confidence = item.get("pseudo_confidence", 0)

        print(f"\n{'='*70}")
        print(f"Task: {task_id} (confidence: {confidence})")
        print(f"Prompt: {prompt[:80]}...")

        # Analyze extraction
        analysis = analyze_extraction(response)
        print(f"\nExtraction Analysis:")
        print(f"  Python blocks: {analysis['python_blocks']}")
        print(f"  JS blocks: {analysis['js_blocks']}")
        print(f"  Java blocks: {analysis['java_blocks']}")
        print(f"  Multi-language: {analysis['is_multi_language']}")
        print(f"  Truncated: {analysis['is_truncated']}")

        if analysis["is_multi_language"]:
            stats["multi_language"] += 1
        if analysis["is_truncated"]:
            stats["truncated"] += 1

        # Extract code
        extracted = extract_code(response)
        print(f"\nExtracted code ({len(extracted)} chars):")
        print("-" * 40)
        # Show first 500 chars
        print(extracted[:500])
        if len(extracted) > 500:
            print("... [truncated for display]")
        print("-" * 40)

        # Try to run against test
        if test_code:
            full_code = f"{extracted}\n\n{test_code}"
            success, output = run_code_in_subprocess(full_code, timeout=5.0)

            print(f"\nExecution result: {'PASS' if success else 'FAIL'}")
            if not success:
                print(f"Error: {output[:300]}")
                stats["failures"].append({
                    "task_id": task_id,
                    "error": output[:200],
                    "multi_lang": analysis["is_multi_language"],
                    "truncated": analysis["is_truncated"],
                })
            else:
                stats["execution_passed"] += 1
                stats["extraction_passed"] += 1

    # Summary
    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}")
    print(f"Total examples: {stats['total']}")
    print(f"Multi-language responses: {stats['multi_language']} ({100*stats['multi_language']/stats['total']:.1f}%)")
    print(f"Truncated responses: {stats['truncated']} ({100*stats['truncated']/stats['total']:.1f}%)")
    print(f"Execution passed: {stats['execution_passed']} ({100*stats['execution_passed']/stats['total']:.1f}%)")

    print(f"\nFailure Analysis:")
    for failure in stats["failures"]:
        print(f"  - {failure['task_id']}: multi_lang={failure['multi_lang']}, truncated={failure['truncated']}")
        print(f"    Error: {failure['error'][:100]}")


if __name__ == "__main__":
    main()
