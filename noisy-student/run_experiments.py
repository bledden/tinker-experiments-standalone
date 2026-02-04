#!/usr/bin/env python3
"""
Run Noisy Student Experiments with Academic-Quality Statistical Analysis.

Main entry point for noisy student training experiments with:
- Ground truth evaluation using real benchmarks (HumanEval, MATH)
- Statistical significance testing (t-tests, effect sizes)
- Multiple seed runs with confidence intervals
- Proper ablation studies

Statistical rigor:
- Minimum 10 seeds per condition
- 95% confidence intervals with t-distribution
- Pairwise comparisons with Hedges' g effect sizes
- Multiple comparison correction (Holm-Bonferroni)
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# Add shared directory to path
sys.path.insert(0, str(Path(__file__).parent / "shared"))
sys.path.insert(0, str(Path(__file__).parent.parent / "shared"))

# Load environment variables from .env
from env_loader import load_env
load_env()

from config import (
    ExperimentConfig,
    TaskType,
    TeacherConfig,
    NoiseConfig,
    StudentConfig,
    IterationConfig,
    PseudoLabelMethod,
    get_config,
    PRESETS,
)
from teacher_ensemble import (
    TeacherEnsemble,
    LLMAsJudge,
    SequentialCouncil,
    SelfConsistencyFilter,
    save_pseudo_labels,
    load_pseudo_labels,
)
from student_trainer import StudentTrainer, IterativeTrainer
from statistics import (
    compute_statistics,
    independent_ttest,
    hedges_g,
    run_full_analysis,
    holm_bonferroni_correction,
    power_analysis,
    StatisticalResult,
    ComparisonResult,
)
from benchmarks import (
    EvaluationResult,
    evaluate_humaneval_problem,
    evaluate_math_problem,
    exact_match,
    token_f1,
    bleu_score,
    compute_inter_rater_agreement,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Constants for academic rigor
MIN_SEEDS_PILOT = 5
MIN_SEEDS_ACADEMIC = 10
RECOMMENDED_SEEDS = 20


def load_unlabeled_data(path: str) -> list:
    """Load unlabeled prompts from file."""
    if path.endswith(".json"):
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, list):
            if isinstance(data[0], str):
                return data
            elif isinstance(data[0], dict):
                return [d.get("prompt", d.get("text", "")) for d in data]
    elif path.endswith(".txt"):
        with open(path) as f:
            return [line.strip() for line in f if line.strip()]
    else:
        raise ValueError(f"Unsupported file format: {path}")

    return []


def load_humaneval_subset(num_samples: int = 50) -> List[Dict]:
    """
    Load a subset of HumanEval for ground truth evaluation.

    Returns list of {prompt, test_cases, solution} dicts.
    """
    # Try to load from local cache first
    humaneval_path = Path(__file__).parent / "data" / "humaneval_subset.json"

    if humaneval_path.exists():
        with open(humaneval_path) as f:
            data = json.load(f)
        return data[:num_samples]

    # Generate synthetic HumanEval-like problems for testing
    logger.warning("HumanEval dataset not found, using synthetic problems")
    problems = []

    templates = [
        {
            "prompt": "def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is prime, False otherwise.\"\"\"",
            "test_cases": [
                ("is_prime(2)", True),
                ("is_prime(4)", False),
                ("is_prime(17)", True),
                ("is_prime(1)", False),
            ],
            "canonical_solution": "    if n < 2:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True",
        },
        {
            "prompt": "def factorial(n: int) -> int:\n    \"\"\"Return the factorial of n.\"\"\"",
            "test_cases": [
                ("factorial(0)", 1),
                ("factorial(1)", 1),
                ("factorial(5)", 120),
                ("factorial(10)", 3628800),
            ],
            "canonical_solution": "    if n <= 1:\n        return 1\n    return n * factorial(n - 1)",
        },
        {
            "prompt": "def reverse_string(s: str) -> str:\n    \"\"\"Return the reversed string.\"\"\"",
            "test_cases": [
                ("reverse_string('hello')", 'olleh'),
                ("reverse_string('')", ''),
                ("reverse_string('a')", 'a'),
            ],
            "canonical_solution": "    return s[::-1]",
        },
        {
            "prompt": "def fibonacci(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number.\"\"\"",
            "test_cases": [
                ("fibonacci(0)", 0),
                ("fibonacci(1)", 1),
                ("fibonacci(10)", 55),
            ],
            "canonical_solution": "    if n <= 1:\n        return n\n    a, b = 0, 1\n    for _ in range(n - 1):\n        a, b = b, a + b\n    return b",
        },
    ]

    for i in range(num_samples):
        template = templates[i % len(templates)].copy()
        template["task_id"] = f"HumanEval/{i}"
        problems.append(template)

    return problems


def load_math_subset(num_samples: int = 50) -> List[Dict]:
    """
    Load a subset of MATH benchmark for ground truth evaluation.

    Returns list of {problem, answer} dicts.
    """
    math_path = Path(__file__).parent / "data" / "math_subset.json"

    if math_path.exists():
        with open(math_path) as f:
            data = json.load(f)
        return data[:num_samples]

    # Generate synthetic MATH-like problems
    logger.warning("MATH dataset not found, using synthetic problems")
    import random

    problems = []
    templates = [
        ("What is {a} + {b}?", lambda a, b: a + b),
        ("What is {a} * {b}?", lambda a, b: a * b),
        ("What is {a} - {b}?", lambda a, b: a - b),
        ("What is {a} divided by {b}?", lambda a, b: a // b if b != 0 else 0),
        ("What is {a}^2?", lambda a, b: a ** 2),
        ("What is the sum of the first {a} positive integers?", lambda a, b: a * (a + 1) // 2),
        ("If x = {a} and y = {b}, what is x + y?", lambda a, b: a + b),
        ("What is {a}% of {b}00?", lambda a, b: a * b),
    ]

    for i in range(num_samples):
        template, answer_fn = templates[i % len(templates)]
        a = random.randint(1, 50)
        b = random.randint(1, 20)
        problem = template.format(a=a, b=b)
        answer = str(answer_fn(a, b))
        problems.append({
            "problem_id": f"MATH/{i}",
            "problem": problem,
            "answer": answer,
        })

    return problems


def generate_synthetic_data(
    task_type: TaskType,
    num_samples: int = 100,
) -> list:
    """Generate synthetic unlabeled data for testing."""
    import random

    if task_type == TaskType.CODE_GENERATION:
        templates = [
            "Write a function to {action} {object}",
            "Create a Python class that {action}",
            "Implement an algorithm to {action} {object}",
            "Write code to parse {object}",
            "Create a function that validates {object}",
        ]
        actions = ["sort", "filter", "transform", "calculate", "search", "merge", "split"]
        objects = ["a list of numbers", "user data", "strings", "dates", "JSON objects", "files"]

    elif task_type == TaskType.MATH_REASONING:
        templates = [
            "What is {a} + {b} * {c}?",
            "If x = {a} and y = {b}, what is x * y + {c}?",
            "Calculate the area of a rectangle with width {a} and height {b}",
            "Solve for x: {a}x + {b} = {c}",
            "What is {a}% of {b}?",
        ]

    elif task_type == TaskType.TEXT_CLASSIFICATION:
        templates = [
            "The movie was {sentiment}. I {reaction} it.",
            "This product is {quality}. Would {recommend} recommend.",
            "The service was {sentiment}. {reaction} experience overall.",
        ]
        sentiments = ["amazing", "terrible", "okay", "fantastic", "disappointing"]
        reactions = ["loved", "hated", "enjoyed", "disliked", "appreciated"]
        qualities = ["excellent", "poor", "mediocre", "outstanding", "subpar"]
        recommends = ["definitely", "never", "probably", "maybe", "not"]

    else:
        raise ValueError(
            f"Unsupported task type: {task_type}. "
            f"Supported types: {[t.value for t in TaskType]}"
        )

    prompts = []
    for i in range(num_samples):
        template = random.choice(templates)

        if task_type == TaskType.CODE_GENERATION:
            prompt = template.format(
                action=random.choice(actions),
                object=random.choice(objects),
            )
        elif task_type == TaskType.MATH_REASONING:
            prompt = template.format(
                a=random.randint(1, 100),
                b=random.randint(1, 100),
                c=random.randint(1, 100),
            )
        elif task_type == TaskType.TEXT_CLASSIFICATION:
            prompt = template.format(
                sentiment=random.choice(sentiments),
                reaction=random.choice(reactions),
                quality=random.choice(qualities),
                recommend=random.choice(recommends),
            )
        else:
            prompt = template.format(n=i)

        prompts.append(prompt)

    return prompts


def evaluate_pseudo_labels_ground_truth(
    pseudo_labels: List,
    ground_truth: List[Dict],
    task_type: TaskType,
) -> Dict:
    """
    Evaluate pseudo-labels against ground truth.

    Returns metrics like exact match, F1, BLEU, pass@1 (for code).

    Args:
        pseudo_labels: List of PseudoLabel dataclass objects or dicts
        ground_truth: List of ground truth dicts
        task_type: The type of task for evaluation
    """
    metrics = {
        "total": len(pseudo_labels),
        "evaluated": 0,
        "exact_match": [],
        "token_f1": [],
        "bleu": [],
    }

    if task_type == TaskType.CODE_GENERATION:
        metrics["pass_at_1"] = []

    # Create ground truth lookup
    gt_lookup = {}
    for item in ground_truth:
        key = item.get("prompt", item.get("problem", ""))[:100]
        gt_lookup[key] = item

    for pl in pseudo_labels:
        # Handle both PseudoLabel dataclass objects and dicts
        if hasattr(pl, 'prompt'):
            prompt = pl.prompt[:100] if pl.prompt else ""
            generated = getattr(pl, 'response', None) or getattr(pl, 'label', "")
        else:
            prompt = pl.get("prompt", "")[:100]
            generated = pl.get("response", pl.get("label", ""))

        if prompt not in gt_lookup:
            continue

        gt = gt_lookup[prompt]

        metrics["evaluated"] += 1

        if task_type == TaskType.CODE_GENERATION:
            # Evaluate code execution
            test_cases = gt.get("test_cases", [])
            result = evaluate_humaneval_problem(generated, test_cases)
            metrics["pass_at_1"].append(1.0 if result.passed else 0.0)

            # Also compute text similarity
            canonical = gt.get("canonical_solution", "")
            metrics["exact_match"].append(exact_match(generated, canonical))
            metrics["token_f1"].append(token_f1(generated, canonical))
            metrics["bleu"].append(bleu_score(generated, canonical))

        elif task_type == TaskType.MATH_REASONING:
            answer = gt.get("answer", "")
            result = evaluate_math_problem(generated, answer)
            metrics["exact_match"].append(1.0 if result.passed else 0.0)
            metrics["token_f1"].append(token_f1(generated, answer))
            metrics["bleu"].append(bleu_score(generated, answer))

        else:
            # Generic text evaluation
            reference = gt.get("reference", gt.get("answer", ""))
            metrics["exact_match"].append(exact_match(generated, reference))
            metrics["token_f1"].append(token_f1(generated, reference))
            metrics["bleu"].append(bleu_score(generated, reference))

    # Compute summary statistics
    summary = {
        "total": metrics["total"],
        "evaluated": metrics["evaluated"],
        "coverage": metrics["evaluated"] / max(metrics["total"], 1),
    }

    for key in ["exact_match", "token_f1", "bleu", "pass_at_1"]:
        if key in metrics and metrics[key]:
            stats = compute_statistics(metrics[key])
            summary[key] = stats.to_dict()

    return summary


def run_pseudo_labeling(
    config: ExperimentConfig,
    unlabeled_data: list,
    output_path: str,
    method: PseudoLabelMethod = PseudoLabelMethod.CONSENSUS_VOTING,
) -> list:
    """Run pseudo-labeling with selected method."""
    logger.info(f"Generating pseudo-labels for {len(unlabeled_data)} samples")
    logger.info(f"Method: {method.value}")

    if method == PseudoLabelMethod.CONSENSUS_VOTING:
        generator = TeacherEnsemble(config.teacher, config.task_type)
        pseudo_labels = generator.generate_pseudo_labels_sync(
            unlabeled_data,
            max_concurrent=10,
        )
        # Only apply consistency filter for larger datasets
        # For small samples, the ensemble already provides quality control
        if len(pseudo_labels) > 20:
            consistency_filter = SelfConsistencyFilter(similarity_threshold=0.5)
            pseudo_labels = consistency_filter.filter_by_consistency(pseudo_labels)

    elif method == PseudoLabelMethod.LLM_AS_JUDGE:
        generator = LLMAsJudge(
            config.teacher,
            config.task_type,
            max_refinement_cycles=config.teacher.max_refinement_cycles,
        )
        pseudo_labels = generator.generate_pseudo_labels_sync(
            unlabeled_data,
            max_concurrent=5,
        )

    elif method == PseudoLabelMethod.SEQUENTIAL_COUNCIL:
        generator = SequentialCouncil(
            config.teacher,
            config.task_type,
            anonymize=config.teacher.anonymize_for_ranking,
        )
        pseudo_labels = generator.generate_pseudo_labels_sync(
            unlabeled_data,
            max_concurrent=3,
        )

    else:
        raise ValueError(f"Unknown method: {method}")

    save_pseudo_labels(pseudo_labels, output_path)
    logger.info(f"Generated {len(pseudo_labels)} pseudo-labels")
    return pseudo_labels


def run_method_comparison(
    config: ExperimentConfig,
    unlabeled_data: list,
    ground_truth: List[Dict],
    n_seeds: int = MIN_SEEDS_ACADEMIC,
    output_dir: str = "./outputs",
) -> Dict:
    """
    Compare pseudo-labeling methods with statistical rigor.

    Runs each method multiple times with different seeds and computes:
    - Mean performance with 95% CI
    - Pairwise statistical comparisons
    - Effect sizes
    """
    os.makedirs(output_dir, exist_ok=True)

    methods = [
        PseudoLabelMethod.CONSENSUS_VOTING,
        PseudoLabelMethod.LLM_AS_JUDGE,
        PseudoLabelMethod.SEQUENTIAL_COUNCIL,
    ]

    results = {
        "experiment": "method_comparison",
        "timestamp": datetime.now().isoformat(),
        "n_seeds": n_seeds,
        "n_samples": len(unlabeled_data),
        "task_type": config.task_type.value,
        "methods": {},
        "comparisons": {},
        "analysis": {},
    }

    # Collect results per method
    method_scores = {method.value: {"pass_at_1": [], "token_f1": [], "bleu": []} for method in methods}

    for method in methods:
        logger.info(f"\n{'='*60}")
        logger.info(f"Testing method: {method.value}")
        logger.info(f"{'='*60}")

        for seed in range(n_seeds):
            logger.info(f"  Seed {seed + 1}/{n_seeds}...")

            # Set seed
            import random
            import numpy as np
            random.seed(seed)
            np.random.seed(seed)

            # Update config
            config.teacher.pseudo_label_method = method

            # Generate pseudo-labels
            pseudo_labels = run_pseudo_labeling(
                config,
                unlabeled_data,
                f"{output_dir}/pseudo_labels_{method.value}_{seed}.json",
                method=method,
            )

            # Evaluate against ground truth
            eval_result = evaluate_pseudo_labels_ground_truth(
                pseudo_labels, ground_truth, config.task_type
            )

            # Collect scores
            for metric in ["pass_at_1", "token_f1", "bleu"]:
                if metric in eval_result:
                    method_scores[method.value][metric].append(
                        eval_result[metric]["mean"]
                    )

        # Compute statistics for this method
        method_stats = {}
        for metric, scores in method_scores[method.value].items():
            if scores:
                method_stats[metric] = compute_statistics(scores).to_dict()

        results["methods"][method.value] = {
            "raw_scores": method_scores[method.value],
            "statistics": method_stats,
        }

    # Pairwise comparisons
    primary_metric = "pass_at_1" if config.task_type == TaskType.CODE_GENERATION else "token_f1"
    p_values = []

    for i, method1 in enumerate(methods):
        for method2 in methods[i + 1:]:
            scores1 = method_scores[method1.value].get(primary_metric, [])
            scores2 = method_scores[method2.value].get(primary_metric, [])

            if scores1 and scores2:
                comparison = independent_ttest(scores1, scores2)
                p_values.append(comparison.p_value)

                results["comparisons"][f"{method1.value}_vs_{method2.value}"] = {
                    **comparison.to_dict(),
                    "metric": primary_metric,
                }

    # Apply Holm-Bonferroni correction
    if p_values:
        corrected_sig = holm_bonferroni_correction(p_values)
        results["analysis"]["correction"] = {
            "method": "Holm-Bonferroni",
            "corrected_significant": corrected_sig,
        }

    # Find best method
    best_method = max(
        results["methods"].items(),
        key=lambda x: x[1]["statistics"].get(primary_metric, {}).get("mean", 0)
    )
    results["analysis"]["best_method"] = {
        "method": best_method[0],
        "metric": primary_metric,
        "mean": best_method[1]["statistics"].get(primary_metric, {}).get("mean", 0),
    }

    # Save results
    with open(f"{output_dir}/method_comparison_results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)

    # Generate report
    generate_method_comparison_report(results, f"{output_dir}/METHOD_COMPARISON.md")

    return results


def run_noise_ablation(
    config: ExperimentConfig,
    pseudo_labels: list,
    n_seeds: int = MIN_SEEDS_ACADEMIC,
    output_dir: str = "./outputs",
) -> Dict:
    """
    Ablation study: Compare training with different noise configurations.

    Tests:
    - No noise (baseline)
    - Dropout only
    - Token masking only
    - Full noise (all augmentations)
    """
    from config import NoiseType

    os.makedirs(output_dir, exist_ok=True)

    noise_configs = {
        "no_noise": NoiseConfig(noise_types=[]),
        "dropout_only": NoiseConfig(noise_types=[NoiseType.DROPOUT]),
        "token_masking": NoiseConfig(noise_types=[NoiseType.TOKEN_MASKING]),
        "full_noise": config.noise,  # Original full config
    }

    results = {
        "experiment": "noise_ablation",
        "timestamp": datetime.now().isoformat(),
        "n_seeds": n_seeds,
        "n_pseudo_labels": len(pseudo_labels),
        "conditions": {},
        "comparisons": {},
        "analysis": {},
    }

    condition_losses = {}

    for condition_name, noise_config in noise_configs.items():
        logger.info(f"\n{'='*60}")
        logger.info(f"Testing condition: {condition_name}")
        logger.info(f"{'='*60}")

        condition_losses[condition_name] = []

        for seed in range(n_seeds):
            logger.info(f"  Seed {seed + 1}/{n_seeds}...")

            # Update config with this noise setting
            exp_config = ExperimentConfig(
                **{**config.__dict__, "noise": noise_config}
            )

            # Set seed
            import random
            import numpy as np
            import torch
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

            # Train
            trainer = StudentTrainer(exp_config)
            trainer.load_model()
            result = trainer.train(pseudo_labels, iteration=0)

            final_loss = result.get("final_loss", result.get("loss", float("inf")))
            condition_losses[condition_name].append(final_loss)

        # Compute statistics
        stats = compute_statistics(condition_losses[condition_name])
        results["conditions"][condition_name] = {
            "raw_losses": condition_losses[condition_name],
            "statistics": stats.to_dict(),
            "noise_types": [nt.value for nt in noise_config.noise_types],
        }

        logger.info(f"  Final loss: {stats}")

    # Pairwise comparisons (all vs no_noise baseline)
    baseline_losses = condition_losses["no_noise"]
    p_values = []

    for condition_name, losses in condition_losses.items():
        if condition_name == "no_noise":
            continue

        comparison = independent_ttest(baseline_losses, losses)
        p_values.append(comparison.p_value)
        results["comparisons"][f"no_noise_vs_{condition_name}"] = comparison.to_dict()

    # Apply correction
    if p_values:
        corrected_sig = holm_bonferroni_correction(p_values)
        results["analysis"]["correction"] = {
            "method": "Holm-Bonferroni",
            "corrected_significant": corrected_sig,
        }

    # Find best condition
    best_condition = min(
        results["conditions"].items(),
        key=lambda x: x[1]["statistics"]["mean"]
    )
    results["analysis"]["best_condition"] = {
        "condition": best_condition[0],
        "mean_loss": best_condition[1]["statistics"]["mean"],
    }

    # Save results
    with open(f"{output_dir}/noise_ablation_results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)

    return results


def run_single_iteration(
    config: ExperimentConfig,
    pseudo_labels: list,
) -> dict:
    """Run single training iteration."""
    trainer = StudentTrainer(config)
    trainer.load_model()

    result = trainer.train(pseudo_labels, iteration=0)

    if config.save_checkpoints:
        trainer.save_checkpoint(
            f"{config.output_dir}/final_model",
            iteration=0,
        )

    return result


def run_iterative_training(
    config: ExperimentConfig,
    unlabeled_data: list,
    initial_pseudo_labels: list = None,
) -> dict:
    """Run full iterative noisy student training."""
    trainer = IterativeTrainer(config)
    return trainer.run(unlabeled_data, initial_pseudo_labels)


def generate_method_comparison_report(results: Dict, output_path: str):
    """Generate markdown report for method comparison."""
    lines = [
        "# Noisy Student: Pseudo-Labeling Method Comparison",
        "",
        f"**Generated:** {results['timestamp']}",
        f"**Seeds per method:** {results['n_seeds']}",
        f"**Task type:** {results['task_type']}",
        "",
        "## Methods Compared",
        "",
        "1. **Consensus Voting**: Parallel generation with Jaccard similarity clustering",
        "2. **LLM-as-Judge**: Generator → Reviewer → Refiner loop",
        "3. **Sequential Council**: Karpathy-style generate → rank → aggregate",
        "",
        "## Results Summary",
        "",
        "| Method | Pass@1 (95% CI) | Token F1 (95% CI) | BLEU (95% CI) |",
        "|--------|-----------------|-------------------|---------------|",
    ]

    for method_name, method_data in results["methods"].items():
        stats = method_data["statistics"]
        pass1 = stats.get("pass_at_1", {})
        f1 = stats.get("token_f1", {})
        bleu_stats = stats.get("bleu", {})

        pass1_str = f"{pass1.get('mean', 0):.3f} [{pass1.get('ci_lower', 0):.3f}, {pass1.get('ci_upper', 0):.3f}]" if pass1 else "N/A"
        f1_str = f"{f1.get('mean', 0):.3f} [{f1.get('ci_lower', 0):.3f}, {f1.get('ci_upper', 0):.3f}]" if f1 else "N/A"
        bleu_str = f"{bleu_stats.get('mean', 0):.3f} [{bleu_stats.get('ci_lower', 0):.3f}, {bleu_stats.get('ci_upper', 0):.3f}]" if bleu_stats else "N/A"

        lines.append(f"| {method_name} | {pass1_str} | {f1_str} | {bleu_str} |")

    lines.extend([
        "",
        "## Statistical Comparisons",
        "",
        "| Comparison | Hedges' g | p-value | Significant |",
        "|------------|-----------|---------|-------------|",
    ])

    for comp_name, comp_data in results["comparisons"].items():
        sig = "Yes*" if comp_data.get("significant", False) else "No"
        lines.append(
            f"| {comp_name.replace('_', ' ')} | "
            f"{comp_data['effect_size']:.3f} ({comp_data.get('interpretation', '')}) | "
            f"{comp_data['p_value']:.4f} | {sig} |"
        )

    if "analysis" in results:
        lines.extend([
            "",
            "## Analysis",
            "",
            f"**Best method:** {results['analysis'].get('best_method', {}).get('method', 'N/A')}",
            f"**Primary metric:** {results['analysis'].get('best_method', {}).get('metric', 'N/A')}",
            "",
        ])

    lines.extend([
        "## Methodology",
        "",
        f"- **Seeds**: {results['n_seeds']} independent random seeds per method",
        "- **Confidence intervals**: 95% CI using t-distribution",
        "- **Effect size**: Hedges' g (bias-corrected Cohen's d)",
        "- **Multiple comparisons**: Holm-Bonferroni correction",
        "",
    ])

    with open(output_path, "w") as f:
        f.write("\n".join(lines))

    logger.info(f"Report saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run Noisy Student experiments with academic-quality statistical analysis"
    )

    parser.add_argument(
        "--experiment",
        type=str,
        choices=["pseudo_label", "train", "iterative", "method_comparison", "noise_ablation", "full"],
        default="full",
        help="Which experiment to run",
    )
    parser.add_argument(
        "--preset",
        type=str,
        choices=list(PRESETS.keys()),
        help="Use a preset configuration",
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=[t.value for t in TaskType],
        default="code_generation",
        help="Task type",
    )
    parser.add_argument(
        "--unlabeled-data",
        type=str,
        help="Path to unlabeled data file",
    )
    parser.add_argument(
        "--pseudo-labels",
        type=str,
        help="Path to existing pseudo-labels file",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=50,
        help="Number of samples to use",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=MIN_SEEDS_ACADEMIC,
        help=f"Number of random seeds (recommended: {RECOMMENDED_SEEDS})",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs",
        help="Output directory",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=3,
        help="Number of training iterations",
    )
    parser.add_argument(
        "--use-tinker",
        action="store_true",
        help="Use Tinker API for teacher models",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["consensus_voting", "llm_as_judge", "sequential_council"],
        default="consensus_voting",
        help="Pseudo-label generation method",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (for single-run experiments)",
    )

    args = parser.parse_args()

    # Setup
    import random
    import numpy as np
    import torch

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Get configuration
    config = get_config(
        preset=args.preset,
        task_type=TaskType(args.task),
        output_dir=args.output_dir,
        seed=args.seed,
    )
    config.teacher.use_tinker_api = args.use_tinker
    config.teacher.pseudo_label_method = PseudoLabelMethod(args.method)
    config.iteration.num_iterations = args.iterations

    os.makedirs(args.output_dir, exist_ok=True)

    # Save config
    with open(f"{args.output_dir}/config.json", "w") as f:
        json.dump(config.__dict__, f, indent=2, default=str)

    # Load data
    if args.unlabeled_data:
        unlabeled_data = load_unlabeled_data(args.unlabeled_data)
    else:
        logger.info(f"Generating {args.num_samples} synthetic samples")
        unlabeled_data = generate_synthetic_data(config.task_type, args.num_samples)

    # Load ground truth for evaluation
    if config.task_type == TaskType.CODE_GENERATION:
        ground_truth = load_humaneval_subset(args.num_samples)
    elif config.task_type == TaskType.MATH_REASONING:
        ground_truth = load_math_subset(args.num_samples)
    else:
        ground_truth = []

    # Load existing pseudo-labels if provided
    pseudo_labels = None
    if args.pseudo_labels:
        pseudo_labels = load_pseudo_labels(args.pseudo_labels)

    # Run experiment
    logger.info(f"Running experiment: {args.experiment}")
    logger.info(f"Task: {config.task_type}")
    logger.info(f"Samples: {len(unlabeled_data)}")
    logger.info(f"Seeds: {args.n_seeds}")

    if args.experiment == "pseudo_label":
        pseudo_labels = run_pseudo_labeling(
            config,
            unlabeled_data,
            f"{args.output_dir}/pseudo_labels.json",
            method=config.teacher.pseudo_label_method,
        )

        # Evaluate against ground truth
        if ground_truth:
            eval_result = evaluate_pseudo_labels_ground_truth(
                pseudo_labels, ground_truth, config.task_type
            )
            with open(f"{args.output_dir}/evaluation.json", "w") as f:
                json.dump(eval_result, f, indent=2, default=float)
            logger.info(f"Evaluation: {eval_result}")

    elif args.experiment == "train":
        if pseudo_labels is None:
            pseudo_labels = run_pseudo_labeling(
                config,
                unlabeled_data,
                f"{args.output_dir}/pseudo_labels.json",
                method=config.teacher.pseudo_label_method,
            )
        result = run_single_iteration(config, pseudo_labels)
        logger.info(f"Training result: {result}")

    elif args.experiment == "iterative":
        result = run_iterative_training(config, unlabeled_data, pseudo_labels)
        logger.info("Iterative training complete")
        with open(f"{args.output_dir}/iterative_results.json", "w") as f:
            json.dump(result, f, indent=2, default=str)

    elif args.experiment == "method_comparison":
        results = run_method_comparison(
            config,
            unlabeled_data,
            ground_truth,
            n_seeds=args.n_seeds,
            output_dir=args.output_dir,
        )
        logger.info(f"Method comparison complete. Best: {results['analysis'].get('best_method', {})}")

    elif args.experiment == "noise_ablation":
        if pseudo_labels is None:
            pseudo_labels = run_pseudo_labeling(
                config,
                unlabeled_data,
                f"{args.output_dir}/pseudo_labels.json",
            )
        results = run_noise_ablation(
            config,
            pseudo_labels,
            n_seeds=args.n_seeds,
            output_dir=args.output_dir,
        )
        logger.info(f"Noise ablation complete. Best: {results['analysis'].get('best_condition', {})}")

    elif args.experiment == "full":
        logger.info("Running full experiment suite")

        # 1. Method comparison
        logger.info("\n" + "=" * 60)
        logger.info("PART 1: Pseudo-labeling Method Comparison")
        logger.info("=" * 60)
        method_results = run_method_comparison(
            config,
            unlabeled_data,
            ground_truth,
            n_seeds=args.n_seeds,
            output_dir=args.output_dir,
        )

        # Use best method for training
        best_method = method_results["analysis"].get("best_method", {}).get("method", "consensus_voting")
        config.teacher.pseudo_label_method = PseudoLabelMethod(best_method)

        # 2. Generate final pseudo-labels
        logger.info("\n" + "=" * 60)
        logger.info("PART 2: Generate pseudo-labels with best method")
        logger.info("=" * 60)
        pseudo_labels = run_pseudo_labeling(
            config,
            unlabeled_data,
            f"{args.output_dir}/pseudo_labels.json",
            method=config.teacher.pseudo_label_method,
        )

        # 3. Noise ablation
        logger.info("\n" + "=" * 60)
        logger.info("PART 3: Noise Ablation Study")
        logger.info("=" * 60)
        noise_results = run_noise_ablation(
            config,
            pseudo_labels,
            n_seeds=args.n_seeds,
            output_dir=args.output_dir,
        )

        # 4. Final iterative training with best settings
        logger.info("\n" + "=" * 60)
        logger.info("PART 4: Iterative Training")
        logger.info("=" * 60)
        training_results = run_iterative_training(config, unlabeled_data, pseudo_labels)

        # Save full results
        full_results = {
            "method_comparison": method_results,
            "noise_ablation": noise_results,
            "training": training_results,
        }
        with open(f"{args.output_dir}/full_results.json", "w") as f:
            json.dump(full_results, f, indent=2, default=str)

    logger.info(f"\nExperiment complete. Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
