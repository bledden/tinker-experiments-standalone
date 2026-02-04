#!/usr/bin/env python3
"""
Noisy Student V3: Data Scarcity Experiment

Tests the core hypothesis: Does self-training help MORE when labeled data is scarce?

Research Question:
    "What is the relationship between labeled data availability and self-training benefit?"

Experiment Design:
    - 5 labeled data conditions: {10, 20, 50, 100, 164} examples
    - Fixed unlabeled pool: 5000+ examples (GSM8K train remainder)
    - 5 seeds per condition for statistical power
    - Total: 25 runs

Expected Novel Finding:
    Self-training benefit scales inversely with labeled data availability.
    i.e., The less labeled data you have, the more self-training helps.

Hypothesis:
    - With 164 labeled (84% baseline): +4% improvement (what we observed)
    - With 10 labeled (~40% baseline?): +20-40% improvement (hypothesis)

This would be publishable because it tells practitioners WHEN to use self-training.

Usage:
    # Run full experiment (25 runs, ~$50-80)
    python run_scarcity_experiment.py

    # Quick test (1 seed per condition)
    python run_scarcity_experiment.py --quick

    # Single condition test
    python run_scarcity_experiment.py --labeled 20 --n-seeds 1
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any
from dataclasses import asdict
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "shared"))
sys.path.insert(0, str(Path(__file__).parent / "shared"))

from env_loader import load_env
load_env()

from iterative_self_trainer import (
    IterativeSelfTrainer,
    IterativeSelfTrainerConfig,
)

logger = logging.getLogger(__name__)

# Experiment conditions
LABELED_CONDITIONS = [10, 20, 50, 100, 164]
DEFAULT_UNLABELED = 5000  # Use most of GSM8K train (~7.5k total)
DEFAULT_SEEDS = 5
DEFAULT_ITERATIONS = 3
DEFAULT_STEPS = 200


def run_condition(
    n_labeled: int,
    n_unlabeled: int,
    seed: int,
    output_dir: str,
    n_iterations: int = DEFAULT_ITERATIONS,
    steps: int = DEFAULT_STEPS,
) -> Dict[str, Any]:
    """Run a single experimental condition."""

    config = IterativeSelfTrainerConfig(
        model_name="Qwen/Qwen3-30B-A3B-Instruct-2507",
        lora_rank=32,
        learning_rate=5e-6,
        n_iterations=n_iterations,
        steps_per_iteration=steps,
        n_consensus_samples=8,
        min_confidence=0.125,
        task_type="math",
        max_labeled=n_labeled,
        max_unlabeled=n_unlabeled,
        assess_every_iteration=True,
        experiment_name=f"scarcity_L{n_labeled}_seed{seed}",
        seed=seed,
        output_dir=f"{output_dir}/L{n_labeled}/seed_{seed}",
    )

    logger.info(f"\n{'#'*60}")
    logger.info(f"# CONDITION: {n_labeled} labeled, seed {seed}")
    logger.info(f"# Unlabeled pool: {n_unlabeled}")
    logger.info(f"# Data ratio: 1:{n_unlabeled // n_labeled}x")
    logger.info(f"{'#'*60}")

    trainer = IterativeSelfTrainer(config)
    trainer.load_data()
    results = trainer.run()

    # Add condition metadata
    results["condition"] = {
        "n_labeled": n_labeled,
        "n_unlabeled": n_unlabeled,
        "data_ratio": n_unlabeled / n_labeled,
        "seed": seed,
    }

    return results


def run_scarcity_experiment(
    labeled_conditions: List[int] = LABELED_CONDITIONS,
    n_unlabeled: int = DEFAULT_UNLABELED,
    n_seeds: int = DEFAULT_SEEDS,
    start_seed: int = 42,
    output_dir: str = "./outputs/scarcity_experiment",
    n_iterations: int = DEFAULT_ITERATIONS,
    steps: int = DEFAULT_STEPS,
) -> Dict[str, Any]:
    """
    Run the full scarcity experiment across all conditions.

    Returns:
        Dictionary with per-condition results and aggregate analysis.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Save experiment config
    experiment_config = {
        "labeled_conditions": labeled_conditions,
        "n_unlabeled": n_unlabeled,
        "n_seeds": n_seeds,
        "start_seed": start_seed,
        "n_iterations": n_iterations,
        "steps": steps,
        "started_at": datetime.now().isoformat(),
    }
    with open(Path(output_dir) / "experiment_config.json", "w") as f:
        json.dump(experiment_config, f, indent=2)

    # Results storage
    all_results = {condition: [] for condition in labeled_conditions}

    # Run all conditions
    total_runs = len(labeled_conditions) * n_seeds
    run_count = 0
    skipped = 0

    for n_labeled in labeled_conditions:
        logger.info(f"\n{'='*60}")
        logger.info(f"STARTING CONDITION: {n_labeled} labeled examples")
        logger.info(f"{'='*60}")

        for i in range(n_seeds):
            seed = start_seed + i
            run_count += 1

            # Resume logic: check if this run already completed successfully
            seed_dir = Path(output_dir) / f"L{n_labeled}" / f"seed_{seed}"
            seed_results_path = seed_dir / "final_results.json"
            if seed_results_path.exists():
                try:
                    with open(seed_results_path) as f:
                        existing = json.load(f)
                    if "summary" in existing and existing["summary"].get("final_pass@1") is not None:
                        logger.info(
                            f"\n[{run_count}/{total_runs}] SKIPPING L={n_labeled}, seed={seed} "
                            f"(already completed: {existing['summary']['initial_pass@1']:.0%} → "
                            f"{existing['summary']['final_pass@1']:.0%})"
                        )
                        # Re-attach condition metadata if missing
                        if "condition" not in existing:
                            existing["condition"] = {
                                "n_labeled": n_labeled,
                                "n_unlabeled": n_unlabeled,
                                "data_ratio": n_unlabeled / n_labeled,
                                "seed": seed,
                            }
                        all_results[n_labeled].append(existing)
                        skipped += 1
                        continue
                except (json.JSONDecodeError, KeyError):
                    logger.warning(f"Corrupt results at {seed_results_path}, re-running")

            logger.info(f"\n[{run_count}/{total_runs}] Running L={n_labeled}, seed={seed}")

            try:
                results = run_condition(
                    n_labeled=n_labeled,
                    n_unlabeled=n_unlabeled,
                    seed=seed,
                    output_dir=output_dir,
                    n_iterations=n_iterations,
                    steps=steps,
                )
                all_results[n_labeled].append(results)

                # Save intermediate progress
                _save_progress(output_dir, all_results, labeled_conditions)

            except Exception as e:
                logger.error(f"Failed: L={n_labeled}, seed={seed}: {e}")
                all_results[n_labeled].append({
                    "error": str(e),
                    "condition": {"n_labeled": n_labeled, "seed": seed},
                })

    if skipped > 0:
        logger.info(f"\nResumed: skipped {skipped} already-completed runs")

    # Compute aggregate statistics
    aggregate = _compute_aggregate_statistics(all_results, labeled_conditions)

    # Save final results
    final_results = {
        "config": experiment_config,
        "per_condition": all_results,
        "aggregate": aggregate,
        "completed_at": datetime.now().isoformat(),
    }

    with open(Path(output_dir) / "final_results.json", "w") as f:
        json.dump(final_results, f, indent=2, default=str)

    # Print summary
    _print_summary(aggregate, labeled_conditions)

    return final_results


def _save_progress(output_dir: str, all_results: Dict, conditions: List[int]):
    """Save intermediate progress."""
    progress = {
        "per_condition": all_results,
        "last_updated": datetime.now().isoformat(),
    }
    with open(Path(output_dir) / "progress.json", "w") as f:
        json.dump(progress, f, indent=2, default=str)


def _compute_aggregate_statistics(
    all_results: Dict[int, List[Dict]],
    conditions: List[int],
) -> Dict[str, Any]:
    """Compute aggregate statistics across conditions."""
    from scipy import stats as scipy_stats

    aggregate = {}

    for n_labeled in conditions:
        results = all_results[n_labeled]

        # Extract metrics
        initial_scores = []
        final_scores = []
        improvements = []

        for r in results:
            if "error" in r:
                continue
            if "summary" not in r:
                continue

            initial = r["summary"].get("initial_pass@1", 0)
            final = r["summary"].get("final_pass@1", 0)

            initial_scores.append(initial)
            final_scores.append(final)
            improvements.append(final - initial)

        if not initial_scores:
            aggregate[n_labeled] = {"error": "No successful runs"}
            continue

        initial_arr = np.array(initial_scores)
        final_arr = np.array(final_scores)
        improvement_arr = np.array(improvements)

        condition_stats = {
            "n_successful_runs": len(initial_scores),
            "initial": {
                "mean": float(np.mean(initial_arr)),
                "std": float(np.std(initial_arr)),
                "min": float(np.min(initial_arr)),
                "max": float(np.max(initial_arr)),
            },
            "final": {
                "mean": float(np.mean(final_arr)),
                "std": float(np.std(final_arr)),
                "min": float(np.min(final_arr)),
                "max": float(np.max(final_arr)),
            },
            "improvement": {
                "mean": float(np.mean(improvement_arr)),
                "std": float(np.std(improvement_arr)),
                "min": float(np.min(improvement_arr)),
                "max": float(np.max(improvement_arr)),
                "all_positive": bool(np.all(improvement_arr > 0)),
            },
            "relative_improvement": {
                "mean": float(np.mean(improvement_arr / np.maximum(initial_arr, 0.01))),
            },
        }

        # Statistical tests
        n = len(initial_scores)
        if n >= 3:
            # Paired t-test: is improvement significant?
            t_stat, p_value = scipy_stats.ttest_rel(final_arr, initial_arr)
            condition_stats["paired_ttest"] = {
                "t_statistic": float(t_stat),
                "p_value": float(p_value),
                "significant": p_value < 0.05,
            }

            # Effect size (Cohen's d for paired samples)
            d = np.mean(improvement_arr) / np.std(improvement_arr) if np.std(improvement_arr) > 0 else 0
            condition_stats["effect_size"] = {
                "cohens_d": float(d),
                "interpretation": _interpret_effect_size(d),
            }

            # 95% CI for improvement
            t_crit = scipy_stats.t.ppf(0.975, n - 1)
            se = np.std(improvement_arr) / np.sqrt(n)
            condition_stats["improvement"]["ci_lower"] = float(np.mean(improvement_arr) - t_crit * se)
            condition_stats["improvement"]["ci_upper"] = float(np.mean(improvement_arr) + t_crit * se)

        aggregate[n_labeled] = condition_stats

    # Cross-condition analysis: correlation between scarcity and improvement
    if len([c for c in conditions if c in aggregate and "error" not in aggregate[c]]) >= 3:
        labeled_sizes = []
        mean_improvements = []
        mean_baselines = []

        for n_labeled in conditions:
            if n_labeled in aggregate and "error" not in aggregate[n_labeled]:
                labeled_sizes.append(n_labeled)
                mean_improvements.append(aggregate[n_labeled]["improvement"]["mean"])
                mean_baselines.append(aggregate[n_labeled]["initial"]["mean"])

        if len(labeled_sizes) >= 3:
            # Correlation: labeled size vs improvement
            r_size_improvement, p_size = scipy_stats.pearsonr(labeled_sizes, mean_improvements)

            # Correlation: baseline vs improvement
            r_baseline_improvement, p_baseline = scipy_stats.pearsonr(mean_baselines, mean_improvements)

            aggregate["cross_condition"] = {
                "labeled_vs_improvement": {
                    "correlation": float(r_size_improvement),
                    "p_value": float(p_size),
                    "interpretation": "negative = less data → more improvement",
                },
                "baseline_vs_improvement": {
                    "correlation": float(r_baseline_improvement),
                    "p_value": float(p_baseline),
                    "interpretation": "negative = lower baseline → more improvement",
                },
            }

    return aggregate


def _interpret_effect_size(d: float) -> str:
    """Interpret Cohen's d effect size."""
    d = abs(d)
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    else:
        return "large"


def _print_summary(aggregate: Dict, conditions: List[int]):
    """Print experiment summary."""
    print("\n" + "=" * 70)
    print("SCARCITY EXPERIMENT RESULTS")
    print("=" * 70)
    print(f"{'Labeled':<10} {'Baseline':<12} {'Final':<12} {'Δ':<12} {'p-value':<10} {'Effect':<10}")
    print("-" * 70)

    for n_labeled in conditions:
        if n_labeled not in aggregate or "error" in aggregate[n_labeled]:
            print(f"{n_labeled:<10} ERROR")
            continue

        stats = aggregate[n_labeled]
        baseline = stats["initial"]["mean"]
        final = stats["final"]["mean"]
        improvement = stats["improvement"]["mean"]

        p_str = "N/A"
        effect_str = "N/A"
        if "paired_ttest" in stats:
            p = stats["paired_ttest"]["p_value"]
            p_str = f"{p:.4f}" if p >= 0.0001 else "<0.0001"
            if stats["paired_ttest"]["significant"]:
                p_str += "*"
        if "effect_size" in stats:
            effect_str = f"{stats['effect_size']['cohens_d']:.2f}"

        print(f"{n_labeled:<10} {baseline:<12.1%} {final:<12.1%} {improvement:+<11.1%} {p_str:<10} {effect_str:<10}")

    print("-" * 70)

    # Cross-condition findings
    if "cross_condition" in aggregate:
        cross = aggregate["cross_condition"]
        print("\nCROSS-CONDITION ANALYSIS:")
        print(f"  Correlation (labeled size vs improvement): r = {cross['labeled_vs_improvement']['correlation']:.3f}")
        print(f"  Correlation (baseline vs improvement):     r = {cross['baseline_vs_improvement']['correlation']:.3f}")

        r = cross["labeled_vs_improvement"]["correlation"]
        if r < -0.5:
            print("\n  → FINDING: Strong negative correlation - less labeled data = MORE benefit from self-training")
        elif r < 0:
            print("\n  → FINDING: Weak negative correlation - some evidence that scarcity increases benefit")
        else:
            print("\n  → FINDING: No evidence that data scarcity increases self-training benefit")

    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Run Noisy Student Scarcity Experiment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Research Question:
    Does self-training help MORE when labeled data is scarce?

Expected Finding:
    Self-training benefit scales inversely with labeled data availability.

Examples:
    # Full experiment (25 runs)
    python run_scarcity_experiment.py

    # Quick test (5 runs, 1 seed per condition)
    python run_scarcity_experiment.py --quick

    # Single condition
    python run_scarcity_experiment.py --labeled 20 --n-seeds 3
        """,
    )

    parser.add_argument(
        "--labeled",
        type=int,
        nargs="+",
        default=LABELED_CONDITIONS,
        help=f"Labeled data sizes to test (default: {LABELED_CONDITIONS})",
    )
    parser.add_argument(
        "--unlabeled",
        type=int,
        default=DEFAULT_UNLABELED,
        help=f"Size of unlabeled pool (default: {DEFAULT_UNLABELED})",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=DEFAULT_SEEDS,
        help=f"Seeds per condition (default: {DEFAULT_SEEDS})",
    )
    parser.add_argument(
        "--start-seed",
        type=int,
        default=42,
        help="Starting seed (default: 42)",
    )
    parser.add_argument(
        "--n-iterations",
        type=int,
        default=DEFAULT_ITERATIONS,
        help=f"Self-training iterations (default: {DEFAULT_ITERATIONS})",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help=f"Training steps per iteration (default: {DEFAULT_STEPS})",
    )
    parser.add_argument(
        "--output-dir",
        default="./outputs/scarcity_experiment",
        help="Output directory",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode: 1 seed, 1 iteration, 50 steps per condition",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose logging",
    )

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Quick mode
    if args.quick:
        args.n_seeds = 1
        args.n_iterations = 1
        args.steps = 50
        logger.info("Quick mode: 1 seed, 1 iteration, 50 steps")

    # Print experiment plan
    total_runs = len(args.labeled) * args.n_seeds
    est_hours = total_runs * 4  # ~4 hours per run based on previous experiments
    est_cost = total_runs * 2  # ~$2 per run estimate

    print("\n" + "=" * 60)
    print("SCARCITY EXPERIMENT PLAN")
    print("=" * 60)
    print(f"Labeled conditions: {args.labeled}")
    print(f"Unlabeled pool:     {args.unlabeled}")
    print(f"Seeds per condition: {args.n_seeds}")
    print(f"Total runs:         {total_runs}")
    print(f"Estimated time:     ~{est_hours} hours")
    print(f"Estimated cost:     ~${est_cost}")
    print("=" * 60 + "\n")

    # Run experiment
    results = run_scarcity_experiment(
        labeled_conditions=args.labeled,
        n_unlabeled=args.unlabeled,
        n_seeds=args.n_seeds,
        start_seed=args.start_seed,
        output_dir=args.output_dir,
        n_iterations=args.n_iterations,
        steps=args.steps,
    )

    print(f"\nResults saved to: {args.output_dir}/final_results.json")


if __name__ == "__main__":
    main()
