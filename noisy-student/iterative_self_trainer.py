"""
Iterative Self-Training for Noisy Student V2.

This module implements the main training loop that:
1. Trains on labeled data with RL (verifiable rewards)
2. Generates pseudo-labels for unlabeled data via consensus
3. Combines labeled + pseudo-labeled data
4. Repeats the cycle

Based on the Thinking Machines Lab proposal and TTRL paper.
"""

import os
import sys
import json
import logging
import random
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict
from datetime import datetime
import numpy as np

# Try to import wandb
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    wandb = None
    WANDB_AVAILABLE = False

sys.path.insert(0, str(Path(__file__).parent.parent / "shared"))
sys.path.insert(0, str(Path(__file__).parent / "shared"))

from env_loader import load_env
load_env()

from tinker_rlvr_trainer import (
    TinkerRLVRTrainer,
    RLVRConfig,
    RLVRConsensusLabeler,
    CodeExecutionReward,
    MathVerificationReward,
)

logger = logging.getLogger(__name__)


# =============================================================================
# DATA LOADING
# =============================================================================

def load_humaneval(path: Optional[str] = None) -> List[Dict]:
    """
    Load HumanEval dataset.

    If path not provided, downloads from HuggingFace datasets.
    """
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    try:
        from datasets import load_dataset
        ds = load_dataset("openai/openai_humaneval", split="test")

        problems = []
        for item in ds:
            problems.append({
                "task_id": item["task_id"],
                "prompt": item["prompt"],
                "canonical_solution": item["canonical_solution"],
                "test": item["test"],
                "entry_point": item["entry_point"],
            })
        return problems
    except ImportError:
        logger.warning("datasets library not installed. Install with: pip install datasets")
        return []


def load_mbpp(path: Optional[str] = None, split: str = "train") -> List[Dict]:
    """
    Load MBPP dataset.

    Args:
        path: Optional path to local MBPP file
        split: "train", "test", or "validation"
    """
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    try:
        from datasets import load_dataset
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split=split)

        problems = []
        for item in ds:
            # Format test cases as assertion string
            test_code = "\n".join(item["test_list"])

            problems.append({
                "task_id": f"mbpp_{item['task_id']}",
                "prompt": item["prompt"],
                "code": item["code"],
                "test": test_code,
                "test_list": item["test_list"],
            })
        return problems
    except ImportError:
        logger.warning("datasets library not installed. Install with: pip install datasets")
        return []


def load_gsm8k(path: Optional[str] = None, split: str = "train") -> List[Dict]:
    """
    Load GSM8K dataset for math reasoning.
    """
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    try:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split=split)

        problems = []
        for i, item in enumerate(ds):
            # Extract final answer from solution
            answer = item["answer"].split("####")[-1].strip()

            problems.append({
                "task_id": f"gsm8k_{i}",
                "prompt": item["question"],
                "solution": item["answer"],
                "answer": answer,
            })
        return problems
    except ImportError:
        logger.warning("datasets library not installed. Install with: pip install datasets")
        return []


def create_code_prompt(problem: Dict) -> str:
    """Create a code generation prompt from a problem."""
    if "prompt" in problem and problem["prompt"].startswith("def "):
        # HumanEval style - prompt is function signature + docstring
        return f"Complete the following Python function:\n\n{problem['prompt']}"
    else:
        # MBPP style - prompt is natural language description
        return f"Write a Python function to solve the following problem:\n\n{problem['prompt']}"


# =============================================================================
# ITERATIVE SELF-TRAINER
# =============================================================================

@dataclass
class IterativeSelfTrainerConfig:
    """Configuration for iterative self-training.

    Key changes from v1 to prevent overfitting:
    - Lower learning rate (5e-6 vs 1e-5)
    - Lower confidence threshold (0.125 vs 0.5) for more pseudo-labels
    - Early stopping enabled in RLVR trainer
    - Weight decay regularization
    """
    # Model and training
    # Using 30B-A3B MoE for better bootstrap capability (4B only got 7.5% pseudo-labels)
    model_name: str = "Qwen/Qwen3-30B-A3B-Instruct-2507"
    lora_rank: int = 32
    learning_rate: float = 5e-6  # Lowered from 1e-5 to prevent overfitting

    # Iteration settings
    n_iterations: int = 3
    steps_per_iteration: int = 200

    # Consensus labeling - lowered thresholds for more pseudo-labels
    # With 8 samples and min_confidence=0.125, we need just 1 verified sample
    n_consensus_samples: int = 8
    min_confidence: float = 0.125  # Lowered from 0.5 - was filtering out too many

    # Data settings
    task_type: str = "code"  # "code" or "math"
    max_labeled: int = 164  # HumanEval size
    max_unlabeled: int = 374  # MBPP train size

    # Assessment
    assess_every_iteration: bool = True

    # Experiment tracking
    experiment_name: str = "noisy_student_v2"
    seed: int = 42

    # Output
    output_dir: str = "./outputs/noisy_student_v2"


@dataclass
class IterationResult:
    """Results from a single iteration."""
    iteration: int
    train_metrics: Dict[str, float]
    test_metrics: Optional[Dict[str, float]]
    pseudo_label_stats: Dict[str, Any]
    combined_data_size: int


class IterativeSelfTrainer:
    """
    Main iterative self-training loop.

    Implements the Thinking Machines proposal:
    1. Initial RL training on labeled data
    2. Consensus labeling of unlabeled data
    3. RL on expanded dataset
    4. Iterative relabeling with improved model
    5. Repeat
    """

    def __init__(self, config: IterativeSelfTrainerConfig):
        self.config = config

        # Set random seed
        random.seed(config.seed)
        np.random.seed(config.seed)

        # Create output directory
        os.makedirs(config.output_dir, exist_ok=True)

        # Initialize RLVR trainer
        rlvr_config = RLVRConfig(
            model_name=config.model_name,
            lora_rank=config.lora_rank,
            learning_rate=config.learning_rate,
            steps_per_iteration=config.steps_per_iteration,
            n_consensus_samples=config.n_consensus_samples,
            confidence_threshold=config.min_confidence,
            n_iterations=config.n_iterations,
            reward_type=config.task_type,
        )
        self.trainer = TinkerRLVRTrainer(rlvr_config)

        # Consensus labeler
        # Note: min_verified=1 means we accept any problem where at least one sample
        # passes verification. This is appropriate for RLVR since verified rewards
        # are ground truth - if code passes tests, it's a valid solution.
        self.labeler = RLVRConsensusLabeler(
            trainer=self.trainer,
            n_samples=config.n_consensus_samples,
            min_verified=max(1, int(config.n_consensus_samples * config.min_confidence)),
        )

        # Data storage
        self.labeled_data: List[Dict] = []
        self.unlabeled_data: List[Dict] = []
        self.test_data: List[Dict] = []
        self.pseudo_labeled_data: List[Dict] = []

        # Results tracking
        self.iteration_results: List[IterationResult] = []

        # wandb
        self._wandb_run = None

    def load_data(
        self,
        labeled_path: Optional[str] = None,
        unlabeled_path: Optional[str] = None,
        test_path: Optional[str] = None,
    ):
        """Load datasets for training."""
        logger.info("Loading datasets...")

        if self.config.task_type == "code":
            # Load HumanEval as labeled data
            self.labeled_data = load_humaneval(labeled_path)
            if self.config.max_labeled:
                self.labeled_data = self.labeled_data[:self.config.max_labeled]

            # Load MBPP train as unlabeled (hide solutions)
            mbpp_train = load_mbpp(unlabeled_path, split="train")
            self.unlabeled_data = []
            for p in mbpp_train[:self.config.max_unlabeled]:
                # Keep only prompt and test, hide solution
                self.unlabeled_data.append({
                    "task_id": p["task_id"],
                    "prompt": p["prompt"],
                    "test": p["test"],
                })

            # Load MBPP test as held-out test set
            self.test_data = load_mbpp(test_path, split="test")

        elif self.config.task_type == "math":
            # Load GSM8K subsets
            gsm8k_train = load_gsm8k(split="train")

            # Split into labeled and unlabeled
            random.shuffle(gsm8k_train)
            self.labeled_data = gsm8k_train[:self.config.max_labeled]
            self.unlabeled_data = gsm8k_train[self.config.max_labeled:self.config.max_labeled + self.config.max_unlabeled]

            # Use test split for held-out assessment
            self.test_data = load_gsm8k(split="test")

        logger.info(f"Loaded {len(self.labeled_data)} labeled, "
                   f"{len(self.unlabeled_data)} unlabeled, "
                   f"{len(self.test_data)} test problems")

    def _init_wandb(self):
        """Initialize wandb tracking."""
        if not WANDB_AVAILABLE:
            return

        try:
            run_name = f"{self.config.experiment_name}_seed{self.config.seed}"
            self._wandb_run = wandb.init(
                project="noisy-student-v2",
                name=run_name,
                config=asdict(self.config),
            )
            logger.info(f"wandb initialized: {wandb.run.url}")
        except Exception as e:
            logger.warning(f"Failed to initialize wandb: {e}")

    def run_iteration(self, iteration: int) -> IterationResult:
        """Run a single iteration of self-training."""
        logger.info(f"\n{'='*60}")
        logger.info(f"ITERATION {iteration + 1}/{self.config.n_iterations}")
        logger.info(f"{'='*60}")

        # Determine training data for this iteration
        if iteration == 0:
            train_data = self.labeled_data
            logger.info(f"Training on {len(train_data)} labeled examples")
        else:
            train_data = self.labeled_data + self.pseudo_labeled_data
            logger.info(f"Training on {len(self.labeled_data)} labeled + "
                       f"{len(self.pseudo_labeled_data)} pseudo-labeled = "
                       f"{len(train_data)} total")

        # Phase 1: RL Training
        logger.info("\n--- Phase 1: RL Training ---")
        train_metrics = self.trainer.train(
            train_problems=train_data,
            eval_problems=self.test_data[:50] if self.test_data else None,
            n_steps=self.config.steps_per_iteration,
        )

        # Refresh sampling client to use updated weights
        self.trainer.refresh_sampling_client()

        # Phase 2: Assessment on held-out test set
        test_metrics = None
        if self.config.assess_every_iteration and self.test_data:
            logger.info("\n--- Phase 2: Test Assessment ---")
            test_metrics = self.trainer.evaluate(self.test_data[:100])
            logger.info(f"Test pass@1: {test_metrics.get('pass@1', 0):.2%}")

            # Log to wandb
            if self._wandb_run:
                wandb.log({
                    f"iter{iteration}/test_pass@1": test_metrics.get("pass@1", 0),
                })

        # Phase 3: Pseudo-labeling (skip on last iteration)
        pseudo_label_stats = {"labeled": 0, "skipped_low_confidence": 0}
        if iteration < self.config.n_iterations - 1:
            logger.info("\n--- Phase 3: Pseudo-labeling ---")

            if self.config.n_iterations > 1 and iteration > 0:
                # Relabel with improved model
                logger.info("Relabeling unlabeled data with improved model...")

            self.pseudo_labeled_data, pseudo_label_stats = self.labeler.label_dataset(
                self.unlabeled_data,
                min_confidence=self.config.min_confidence,
            )

            logger.info(f"Generated {len(self.pseudo_labeled_data)} pseudo-labels")

            # Log to wandb
            if self._wandb_run:
                wandb.log({
                    f"iter{iteration}/pseudo_labels": len(self.pseudo_labeled_data),
                    f"iter{iteration}/pseudo_label_rate": pseudo_label_stats.get("avg_confidence", 0),
                })

        # Create result
        result = IterationResult(
            iteration=iteration,
            train_metrics=train_metrics,
            test_metrics=test_metrics,
            pseudo_label_stats=pseudo_label_stats,
            combined_data_size=len(train_data),
        )

        self.iteration_results.append(result)

        # Save intermediate results
        self._save_iteration_results(iteration, result)

        return result

    def _get_checkpoint_path(self) -> Path:
        """Get path to checkpoint file."""
        return Path(self.config.output_dir) / "checkpoint.json"

    def _save_checkpoint(self, iteration: int):
        """Save checkpoint for resuming interrupted runs."""
        checkpoint = {
            "completed_iteration": iteration,
            "iteration_results": [
                {
                    "iteration": r.iteration,
                    "train_metrics": r.train_metrics,
                    "test_metrics": r.test_metrics,
                    "pseudo_label_stats": r.pseudo_label_stats,
                    "combined_data_size": r.combined_data_size,
                }
                for r in self.iteration_results
            ],
            "pseudo_labeled_data": self.pseudo_labeled_data,
            "config": asdict(self.config),
            "last_updated": datetime.now().isoformat(),
        }
        try:
            with open(self._get_checkpoint_path(), 'w') as f:
                json.dump(checkpoint, f, indent=2)
            logger.info(f"Checkpoint saved: iteration {iteration} completed")
        except Exception as e:
            logger.warning(f"Failed to save checkpoint: {e}")

    def _load_checkpoint(self) -> Optional[int]:
        """Load checkpoint and return the last completed iteration, or None if no checkpoint."""
        checkpoint_path = self._get_checkpoint_path()
        if not checkpoint_path.exists():
            return None

        try:
            with open(checkpoint_path, 'r') as f:
                checkpoint = json.load(f)

            # Restore iteration results
            for r in checkpoint.get("iteration_results", []):
                self.iteration_results.append(IterationResult(
                    iteration=r["iteration"],
                    train_metrics=r["train_metrics"],
                    test_metrics=r["test_metrics"],
                    pseudo_label_stats=r["pseudo_label_stats"],
                    combined_data_size=r["combined_data_size"],
                ))

            # Restore pseudo-labeled data
            self.pseudo_labeled_data = checkpoint.get("pseudo_labeled_data", [])

            completed = checkpoint.get("completed_iteration", -1)
            logger.info(f"Loaded checkpoint: {completed + 1} iterations completed")
            return completed

        except Exception as e:
            logger.warning(f"Failed to load checkpoint: {e}")
            return None

    def run(self) -> Dict[str, Any]:
        """Run the full iterative self-training loop with checkpoint/resume support."""
        logger.info("\n" + "="*60)
        logger.info("STARTING ITERATIVE SELF-TRAINING")
        logger.info("="*60)
        logger.info(f"Model: {self.config.model_name}")
        logger.info(f"Iterations: {self.config.n_iterations}")
        logger.info(f"Steps per iteration: {self.config.steps_per_iteration}")
        logger.info(f"Task type: {self.config.task_type}")

        # Initialize wandb
        self._init_wandb()

        # Load data if not already loaded
        if not self.labeled_data:
            self.load_data()

        # Try to load checkpoint
        start_iteration = 0
        last_completed = self._load_checkpoint()
        if last_completed is not None:
            start_iteration = last_completed + 1
            logger.info(f"Resuming from iteration {start_iteration}")

        # Run iterations
        for iteration in range(start_iteration, self.config.n_iterations):
            result = self.run_iteration(iteration)

            # Save checkpoint after each iteration
            self._save_checkpoint(iteration)

            # Check for reward hacking / collapse
            if result.test_metrics:
                current_score = result.test_metrics.get("pass@1", 0)
                if iteration > 0:
                    prev_result = self.iteration_results[-2]
                    prev_score = prev_result.test_metrics.get("pass@1", 0) if prev_result.test_metrics else 0
                    if current_score < prev_score * 0.8:
                        logger.warning("Potential reward hacking detected! Score dropped significantly.")
                        logger.warning(f"Previous: {prev_score:.2%}, Current: {current_score:.2%}")

        # Final results
        final_results = self._compile_final_results()

        # Save final results
        self._save_final_results(final_results)

        # Close wandb
        if self._wandb_run:
            wandb.finish()

        return final_results

    def _save_iteration_results(self, iteration: int, result: IterationResult):
        """Save results after each iteration."""
        path = Path(self.config.output_dir) / f"iteration_{iteration}.json"
        with open(path, "w") as f:
            json.dump({
                "iteration": result.iteration,
                "train_metrics": result.train_metrics,
                "test_metrics": result.test_metrics,
                "pseudo_label_stats": result.pseudo_label_stats,
                "combined_data_size": result.combined_data_size,
            }, f, indent=2)

    def _compile_final_results(self) -> Dict[str, Any]:
        """Compile final results from all iterations."""
        results = {
            "config": asdict(self.config),
            "iterations": [],
            "summary": {},
        }

        for result in self.iteration_results:
            results["iterations"].append({
                "iteration": result.iteration,
                "train_metrics": result.train_metrics,
                "test_metrics": result.test_metrics,
                "pseudo_label_stats": result.pseudo_label_stats,
                "combined_data_size": result.combined_data_size,
            })

        # Summary statistics
        if self.iteration_results:
            first_test = self.iteration_results[0].test_metrics
            last_test = self.iteration_results[-1].test_metrics

            if first_test and last_test:
                results["summary"] = {
                    "initial_pass@1": first_test.get("pass@1", 0),
                    "final_pass@1": last_test.get("pass@1", 0),
                    "improvement": last_test.get("pass@1", 0) - first_test.get("pass@1", 0),
                    "relative_improvement": (
                        (last_test.get("pass@1", 0) - first_test.get("pass@1", 0)) /
                        max(first_test.get("pass@1", 0), 0.01)
                    ),
                    "total_pseudo_labels": sum(
                        r.pseudo_label_stats.get("labeled", 0)
                        for r in self.iteration_results
                    ),
                }

        return results

    def _save_final_results(self, results: Dict[str, Any]):
        """Save final results."""
        path = Path(self.config.output_dir) / "final_results.json"
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Final results saved to {path}")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run iterative self-training")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--task", default="code", choices=["code", "math"])
    parser.add_argument("--n-iterations", type=int, default=3)
    parser.add_argument("--steps-per-iteration", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="./outputs/noisy_student_v2")
    args = parser.parse_args()

    config = IterativeSelfTrainerConfig(
        model_name=args.model,
        task_type=args.task,
        n_iterations=args.n_iterations,
        steps_per_iteration=args.steps_per_iteration,
        seed=args.seed,
        output_dir=args.output_dir,
    )

    trainer = IterativeSelfTrainer(config)
    trainer.load_data()
    results = trainer.run()

    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE")
    print("="*60)
    if "summary" in results:
        print(f"Initial pass@1: {results['summary'].get('initial_pass@1', 0):.2%}")
        print(f"Final pass@1: {results['summary'].get('final_pass@1', 0):.2%}")
        print(f"Improvement: {results['summary'].get('improvement', 0):.2%}")
