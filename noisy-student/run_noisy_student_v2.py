#!/usr/bin/env python3
"""
Noisy Student V2: RLVR with Iterative Self-Training

Main entry point for running the V2 experiment as specified in EXPERIMENT_V2_DESIGN.md.

This script implements the Thinking Machines Lab proposal:
- RL training with verifiable rewards (code execution / math checking)
- Consensus-based pseudo-labeling (no explicit noise injection)
- Iterative self-training cycles

Usage:
    # Run with defaults (code generation, 3 iterations)
    python run_noisy_student_v2.py

    # Run with multiple seeds for statistical rigor
    python run_noisy_student_v2.py --n-seeds 10

    # Run math task
    python run_noisy_student_v2.py --task math --n-seeds 5

    # Quick test run
    python run_noisy_student_v2.py --n-iterations 1 --steps 50 --quick

References:
- EXPERIMENT_V2_DESIGN.md - Full experiment specification
- EXPERIMENT_REPORT.md - V1 results (negative result on token dropout)
- https://github.com/thinking-machines-lab/tinker-project-ideas/blob/main/noisy-student.md
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import asdict
import numpy as np

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent / "shared"))
sys.path.insert(0, str(Path(__file__).parent / "shared"))

from env_loader import load_env
load_env()

from iterative_self_trainer import (
    IterativeSelfTrainer,
    IterativeSelfTrainerConfig,
)

# Try to import statistics utilities
try:
    from statistics import compute_statistics, independent_ttest, hedges_g
    STATS_AVAILABLE = True
except ImportError:
    STATS_AVAILABLE = False

logger = logging.getLogger(__name__)


def run_single_seed(
    seed: int,
    config: IterativeSelfTrainerConfig,
) -> Dict[str, Any]:
    """Run experiment with a single seed."""
    config.seed = seed
    config.output_dir = f"{config.output_dir}/seed_{seed}"
    config.experiment_name = f"{config.experiment_name}_seed{seed}"

    logger.info(f"\n{'#'*60}")
    logger.info(f"# SEED {seed}")
    logger.info(f"{'#'*60}")

    trainer = IterativeSelfTrainer(config)
    trainer.load_data()
    results = trainer.run()

    return results


def run_multi_seed_experiment(
    base_config: IterativeSelfTrainerConfig,
    n_seeds: int = 10,
    start_seed: int = 0,
) -> Dict[str, Any]:
    """
    Run experiment with multiple seeds for statistical rigor.

    Returns aggregated results with confidence intervals.
    """
    all_results = []
    all_initial_scores = []
    all_final_scores = []

    for i in range(n_seeds):
        seed = start_seed + i
        config = IterativeSelfTrainerConfig(**asdict(base_config))

        results = run_single_seed(seed, config)
        all_results.append(results)

        if "summary" in results:
            all_initial_scores.append(results["summary"].get("initial_pass@1", 0))
            all_final_scores.append(results["summary"].get("final_pass@1", 0))

    # Compute aggregate statistics
    aggregate = {
        "n_seeds": n_seeds,
        "config": asdict(base_config),
        "per_seed_results": all_results,
    }

    if all_initial_scores and all_final_scores:
        initial_arr = np.array(all_initial_scores)
        final_arr = np.array(all_final_scores)
        improvement_arr = final_arr - initial_arr

        aggregate["statistics"] = {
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
                "all_positive": bool(np.all(improvement_arr > 0)),
            },
        }

        # Confidence interval (95%)
        if n_seeds > 1:
            from scipy import stats as scipy_stats
            t_crit = scipy_stats.t.ppf(0.975, n_seeds - 1)
            se = np.std(final_arr) / np.sqrt(n_seeds)
            aggregate["statistics"]["final"]["ci_lower"] = float(np.mean(final_arr) - t_crit * se)
            aggregate["statistics"]["final"]["ci_upper"] = float(np.mean(final_arr) + t_crit * se)

        # Paired t-test: is improvement significant?
        if n_seeds >= 3:
            try:
                t_stat, p_value = scipy_stats.ttest_rel(final_arr, initial_arr)
                aggregate["statistics"]["paired_ttest"] = {
                    "t_statistic": float(t_stat),
                    "p_value": float(p_value),
                    "significant": p_value < 0.05,
                }
            except:
                pass

    return aggregate


def main():
    parser = argparse.ArgumentParser(
        description="Run Noisy Student V2: RLVR with Iterative Self-Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Standard run with 10 seeds
    python run_noisy_student_v2.py --n-seeds 10

    # Quick test (1 iteration, 50 steps)
    python run_noisy_student_v2.py --quick

    # Math task instead of code
    python run_noisy_student_v2.py --task math --n-seeds 5

    # Custom model and settings
    python run_noisy_student_v2.py --model meta-llama/Llama-3.2-3B --lora-rank 16
        """,
    )

    # Task settings
    parser.add_argument(
        "--task",
        default="code",
        choices=["code", "math"],
        help="Task type: code (HumanEval/MBPP) or math (GSM8K)",
    )

    # Model settings
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-30B-A3B-Instruct-2507",
        help="Model name (must be supported by Tinker SDK). Using 30B-A3B MoE for better bootstrap.",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=32,
        help="LoRA rank for training",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-6,
        help="Learning rate (lowered from 1e-5 to prevent overfitting)",
    )

    # Training settings
    parser.add_argument(
        "--n-iterations",
        type=int,
        default=3,
        help="Number of self-training iterations",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=200,
        help="Training steps per iteration",
    )

    # Consensus settings
    parser.add_argument(
        "--n-consensus",
        type=int,
        default=8,
        help="Number of samples for consensus labeling",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.125,
        help="Minimum confidence threshold for pseudo-labels (lowered from 0.5 for more labels)",
    )

    # Experiment settings
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=1,
        help="Number of random seeds for statistical rigor",
    )
    parser.add_argument(
        "--start-seed",
        type=int,
        default=42,
        help="Starting random seed",
    )
    parser.add_argument(
        "--output-dir",
        default="./outputs/noisy_student_v2",
        help="Output directory for results",
    )
    parser.add_argument(
        "--name",
        default="noisy_student_v2",
        help="Experiment name for wandb",
    )

    # Quick test mode
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick test mode (1 iteration, 50 steps)",
    )

    # Logging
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
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                Path(args.output_dir) / "experiment.log"
                if os.path.exists(args.output_dir)
                else "experiment.log"
            ),
        ],
    )

    # Quick mode overrides
    if args.quick:
        args.n_iterations = 1
        args.steps = 50
        args.n_seeds = 1
        logger.info("Quick mode enabled: 1 iteration, 50 steps, 1 seed")

    # Create config
    config = IterativeSelfTrainerConfig(
        model_name=args.model,
        lora_rank=args.lora_rank,
        learning_rate=args.lr,
        n_iterations=args.n_iterations,
        steps_per_iteration=args.steps,
        n_consensus_samples=args.n_consensus,
        min_confidence=args.confidence,
        task_type=args.task,
        experiment_name=args.name,
        seed=args.start_seed,
        output_dir=args.output_dir,
    )

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Save config
    with open(Path(args.output_dir) / "config.json", "w") as f:
        json.dump(asdict(config), f, indent=2)

    # Print experiment info
    print("\n" + "=" * 60)
    print("NOISY STUDENT V2: RLVR WITH ITERATIVE SELF-TRAINING")
    print("=" * 60)
    print(f"Task:           {args.task}")
    print(f"Model:          {args.model}")
    print(f"LoRA rank:      {args.lora_rank}")
    print(f"Iterations:     {args.n_iterations}")
    print(f"Steps/iter:     {args.steps}")
    print(f"Seeds:          {args.n_seeds}")
    print(f"Output:         {args.output_dir}")
    print("=" * 60 + "\n")

    # Run experiment
    if args.n_seeds == 1:
        results = run_single_seed(args.start_seed, config)
    else:
        results = run_multi_seed_experiment(
            base_config=config,
            n_seeds=args.n_seeds,
            start_seed=args.start_seed,
        )

    # Save final results
    results_path = Path(args.output_dir) / "aggregate_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    # Print summary
    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)

    if args.n_seeds == 1:
        if "summary" in results:
            summary = results["summary"]
            print(f"Initial pass@1:  {summary.get('initial_pass@1', 0):.2%}")
            print(f"Final pass@1:    {summary.get('final_pass@1', 0):.2%}")
            print(f"Improvement:     {summary.get('improvement', 0):.2%}")
            print(f"Pseudo-labels:   {summary.get('total_pseudo_labels', 0)}")
    else:
        if "statistics" in results:
            stats = results["statistics"]
            print(f"Seeds:           {args.n_seeds}")
            print(f"Initial pass@1:  {stats['initial']['mean']:.2%} (+/- {stats['initial']['std']:.2%})")
            print(f"Final pass@1:    {stats['final']['mean']:.2%} (+/- {stats['final']['std']:.2%})")
            print(f"Improvement:     {stats['improvement']['mean']:.2%} (+/- {stats['improvement']['std']:.2%})")

            if "paired_ttest" in stats:
                ttest = stats["paired_ttest"]
                sig = "YES" if ttest["significant"] else "NO"
                print(f"Significant:     {sig} (p={ttest['p_value']:.4f})")

            if "ci_lower" in stats["final"]:
                print(f"95% CI:          [{stats['final']['ci_lower']:.2%}, {stats['final']['ci_upper']:.2%}]")

    print(f"\nResults saved to: {results_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
