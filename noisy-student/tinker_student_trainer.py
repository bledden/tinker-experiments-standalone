"""
Noisy Student Trainer using Tinker SDK for GPU Training.

This module provides a student trainer that uses Tinker's training API
instead of local PyTorch training.

Key features:
- Uses Tinker TrainingClient with LoRA for student training
- Applies noise augmentation (token masking, dropout) to inputs
- Supports confidence-weighted training loss
- Integrates with TeacherEnsemble for pseudo-label generation

See: https://tinker-docs.thinkingmachines.ai
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

# Try to import wandb for experiment tracking
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    wandb = None
    WANDB_AVAILABLE = False

sys.path.insert(0, str(Path(__file__).parent.parent / "shared"))
sys.path.insert(0, str(Path(__file__).parent / "shared"))

# Load environment variables from .env
from env_loader import load_env
load_env()

from config import ExperimentConfig, StudentConfig, NoiseConfig
from teacher_ensemble import PseudoLabel, TeacherEnsemble
from noise_augmentation import NoiseAugmentor

logger = logging.getLogger(__name__)


@dataclass
class TinkerStudentConfig:
    """Configuration for Tinker SDK student training."""
    model_name: str = "Qwen/Qwen3-4B-Instruct-2507"  # Compact model for student
    lora_rank: int = 32
    learning_rate: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.95


class TinkerStudentTrainer:
    """
    Student trainer using Tinker SDK for GPU training.

    This trainer:
    1. Uses Tinker TrainingClient for actual GPU training with LoRA
    2. Applies noise augmentation to pseudo-labeled data
    3. Supports confidence-weighted loss
    """

    def __init__(
        self,
        config: TinkerStudentConfig,
        noise_config: Optional[NoiseConfig] = None,
        experiment_config: Optional[ExperimentConfig] = None,
    ):
        self.config = config
        self.noise_config = noise_config or NoiseConfig()
        self.experiment_config = experiment_config

        # Tinker clients (initialized lazily)
        self._service_client = None
        self._training_client = None
        self._sampling_client = None
        self._tokenizer = None
        self._renderer = None

        # Noise augmentor
        self.augmentor = NoiseAugmentor(self.noise_config)

        # Training state
        self.history = []
        self.global_step = 0
        self._wandb_run = None

    def _init_wandb(self, run_name: str = None, condition: str = "with_noise"):
        """Initialize wandb for experiment tracking."""
        if not WANDB_AVAILABLE:
            logger.info("wandb not available, skipping initialization")
            return

        try:
            self._wandb_run = wandb.init(
                project="noisy-student",
                name=run_name or f"tinker_{condition}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                config={
                    "model_name": self.config.model_name,
                    "lora_rank": self.config.lora_rank,
                    "learning_rate": self.config.learning_rate,
                    "condition": condition,
                },
                reinit=True,
            )
            logger.info(f"wandb initialized: {self._wandb_run.url}")
        except Exception as e:
            logger.warning(f"Failed to initialize wandb: {e}")
            self._wandb_run = None

    def _log_wandb(self, metrics: Dict[str, Any], step: int = None):
        """Log metrics to wandb if available."""
        if self._wandb_run is not None:
            try:
                wandb.log(metrics, step=step)
            except Exception as e:
                logger.warning(f"wandb log failed: {e}")

    def _finish_wandb(self):
        """Finish wandb run."""
        if self._wandb_run is not None:
            try:
                wandb.finish()
            except Exception:
                pass
            self._wandb_run = None

    def _check_tinker_available(self) -> bool:
        """Check if Tinker SDK is available."""
        try:
            import tinker
            if not os.getenv("TINKER_API_KEY"):
                logger.error("TINKER_API_KEY not set")
                return False
            return True
        except ImportError:
            logger.error("Tinker SDK not installed. Run: pip install tinker tinker-cookbook")
            return False

    def initialize(self):
        """Initialize Tinker clients."""
        if not self._check_tinker_available():
            raise ImportError("Tinker SDK not available")

        import tinker
        from tinker_cookbook import renderers

        logger.info(f"Initializing Tinker student training session...")
        logger.info(f"  Model: {self.config.model_name}")
        logger.info(f"  LoRA rank: {self.config.lora_rank}")

        # Initialize service client
        self._service_client = tinker.ServiceClient()

        # Create training client with LoRA
        self._training_client = self._service_client.create_lora_training_client(
            base_model=self.config.model_name,
            rank=self.config.lora_rank,
        )

        # Create sampling client for generation
        self._sampling_client = self._training_client.save_weights_and_get_sampling_client(
            name="init"
        )

        # Get tokenizer from training client (properly authenticated)
        self._tokenizer = self._training_client.get_tokenizer()
        if "llama" in self.config.model_name.lower():
            self._renderer = renderers.get_renderer("llama3", self._tokenizer)
        else:
            self._renderer = renderers.get_renderer("qwen3", self._tokenizer)

        logger.info("Tinker clients initialized successfully")

    def train_step(
        self,
        prompt: str,
        label: str,
        confidence: float = 1.0,
        apply_noise: bool = True,
    ) -> Dict[str, float]:
        """
        Perform a single training step.

        Args:
            prompt: Input prompt
            label: Pseudo-labeled response
            confidence: Confidence weight (0-1)
            apply_noise: Whether to apply noise augmentation

        Returns:
            Training metrics
        """
        import tinker
        from tinker import types

        # Apply noise augmentation
        if apply_noise:
            augmented = self.augmentor.augment(prompt, label)
            prompt = augmented["prompt"]
            label = augmented["label"]

        # Build supervised example
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": label},
        ]

        # build_supervised_example returns (ModelInput, weights_tensor)
        model_input, weights_tensor = self._renderer.build_supervised_example(messages)
        tokens = model_input.to_ints()
        weights = weights_tensor.tolist()

        # Apply confidence weighting to the loss weights
        # Scale weights by confidence score
        weighted = [w * confidence for w in weights]

        # Create training datum
        datum = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tokens,
                "weights": weighted,
            }
        )

        # Forward-backward pass + optimizer step (1 clock cycle)
        fwd_bwd_future = self._training_client.forward_backward(
            [datum], loss_fn="cross_entropy"
        )
        optim_future = self._training_client.optim_step(
            types.AdamParams(
                learning_rate=self.config.learning_rate,
                beta1=self.config.beta1,
                beta2=self.config.beta2,
            )
        )

        fwd_bwd_result = fwd_bwd_future.result()
        optim_result = optim_future.result()

        self.global_step += 1

        return fwd_bwd_result.metrics

    def train_on_pseudo_labels(
        self,
        pseudo_labels: List[PseudoLabel],
        max_steps: Optional[int] = None,
        eval_every: int = 10,
        apply_noise: bool = True,
        min_confidence: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Train on a list of pseudo-labels.

        Args:
            pseudo_labels: List of PseudoLabel objects
            max_steps: Maximum training steps (defaults to len(pseudo_labels))
            eval_every: Log progress every N steps
            apply_noise: Whether to apply noise augmentation
            min_confidence: Minimum confidence threshold for training

        Returns:
            Training results
        """
        # Filter by confidence
        filtered = [pl for pl in pseudo_labels if pl.confidence >= min_confidence]
        logger.info(f"Training on {len(filtered)}/{len(pseudo_labels)} pseudo-labels (conf >= {min_confidence})")

        if max_steps is None:
            max_steps = len(filtered)

        self.history = []
        total_loss = 0.0

        for step, pl in enumerate(filtered[:max_steps]):
            metrics = self.train_step(
                prompt=pl.prompt,
                label=pl.label,
                confidence=pl.confidence,
                apply_noise=apply_noise,
            )

            loss = metrics.get("loss:sum", 0.0)
            total_loss += loss

            self.history.append({
                "step": step,
                "loss": loss,
                "confidence": pl.confidence,
            })

            if step % eval_every == 0:
                avg_loss = total_loss / (step + 1)
                logger.info(f"Step {step}/{max_steps}: loss={loss:.4f}, avg_loss={avg_loss:.4f}")

                # Log to wandb
                self._log_wandb({
                    "train/loss": loss,
                    "train/avg_loss": avg_loss,
                    "train/confidence": pl.confidence,
                    "train/step": step,
                }, step=step)

        # Save final checkpoint
        checkpoint_name = f"student_final_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self._sampling_client = self._training_client.save_weights_and_get_sampling_client(
            name=checkpoint_name
        )

        return {
            "history": self.history,
            "final_loss": self.history[-1]["loss"] if self.history else 0.0,
            "avg_loss": total_loss / len(self.history) if self.history else 0.0,
            "n_steps": len(self.history),
            "checkpoint": checkpoint_name,
        }

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> str:
        """Generate using current student weights."""
        import tinker

        messages = [{"role": "user", "content": prompt}]
        model_input = self._renderer.build_generation_prompt(messages)

        sampling_params = tinker.SamplingParams(
            max_tokens=max_tokens,
            temperature=max(temperature, 0.01),
        )

        result = self._sampling_client.sample(
            prompt=model_input,
            sampling_params=sampling_params,
            num_samples=1,
        ).result()

        if result.sequences:
            tokens = result.sequences[0].tokens
            parsed_message, _ = self._renderer.parse_response(tokens)
            if parsed_message and "content" in parsed_message:
                return parsed_message["content"]
            return self._tokenizer.decode(tokens, skip_special_tokens=True)

        return ""

    def refresh_sampling_client(self, name: str = "latest"):
        """Update sampling client with current training weights."""
        self._sampling_client = self._training_client.save_weights_and_get_sampling_client(
            name=name
        )


def run_noisy_student_experiment(
    unlabeled_prompts: List[str],
    n_seeds: int = 3,
    max_steps: int = 50,
    noise_enabled: bool = True,
    output_dir: str = "./outputs/tinker_noisy_student",
) -> Dict[str, Any]:
    """
    Run noisy student experiment with Tinker SDK.

    Args:
        unlabeled_prompts: List of unlabeled prompts
        n_seeds: Number of random seeds
        max_steps: Training steps per seed
        noise_enabled: Whether to apply noise augmentation
        output_dir: Output directory

    Returns:
        Experiment results
    """
    from config import TeacherConfig, TaskType

    os.makedirs(output_dir, exist_ok=True)

    results = {
        "experiment": "noisy_student_tinker",
        "timestamp": datetime.now().isoformat(),
        "n_seeds": n_seeds,
        "max_steps": max_steps,
        "noise_enabled": noise_enabled,
        "n_prompts": len(unlabeled_prompts),
        "conditions": {
            "with_noise": {"final_losses": [], "avg_losses": []},
            "without_noise": {"final_losses": [], "avg_losses": []},
        },
    }

    # Generate pseudo-labels using teacher ensemble (once, shared across seeds)
    logger.info("Generating pseudo-labels with teacher ensemble...")
    teacher_config = TeacherConfig(
        model_ids=["Qwen/Qwen3-30B-A3B"],  # Use Qwen (Llama 3 has private tokenizer bug)
        use_tinker_api=True,
    )
    ensemble = TeacherEnsemble(teacher_config, TaskType.CODE_GENERATION)
    pseudo_labels = ensemble.generate_pseudo_labels_sync(unlabeled_prompts)
    logger.info(f"Generated {len(pseudo_labels)} pseudo-labels")

    # Save pseudo-labels
    from teacher_ensemble import save_pseudo_labels
    save_pseudo_labels(pseudo_labels, f"{output_dir}/pseudo_labels.json")

    for seed in range(n_seeds):
        logger.info(f"\n{'='*60}")
        logger.info(f"SEED {seed + 1}/{n_seeds}")
        logger.info(f"{'='*60}")

        for condition, apply_noise in [("with_noise", True), ("without_noise", False)]:
            if not noise_enabled and condition == "with_noise":
                continue

            logger.info(f"\n--- {condition} ---")

            config = TinkerStudentConfig()
            noise_config = NoiseConfig() if apply_noise else NoiseConfig(noise_types=[])

            trainer = TinkerStudentTrainer(config, noise_config)
            trainer.initialize()

            # Initialize wandb for this run
            trainer._init_wandb(
                run_name=f"noisy_student_seed{seed}_{condition}",
                condition=condition,
            )

            result = trainer.train_on_pseudo_labels(
                pseudo_labels,
                max_steps=max_steps,
                eval_every=max(1, max_steps // 5),
                apply_noise=apply_noise,
            )

            # Finish wandb run
            trainer._finish_wandb()

            results["conditions"][condition]["final_losses"].append(result["final_loss"])
            results["conditions"][condition]["avg_losses"].append(result["avg_loss"])

            logger.info(f"{condition}: final_loss={result['final_loss']:.4f}, avg_loss={result['avg_loss']:.4f}")

        # Save intermediate results
        with open(f"{output_dir}/intermediate_seed{seed}.json", "w") as f:
            json.dump(results, f, indent=2, default=float)

    # Compute statistics
    from statistics import compute_statistics, independent_ttest

    for condition in ["with_noise", "without_noise"]:
        if results["conditions"][condition]["final_losses"]:
            stats = compute_statistics(results["conditions"][condition]["final_losses"])
            results["conditions"][condition]["statistics"] = stats.to_dict()

    # Compare noise vs no noise
    if (results["conditions"]["with_noise"]["final_losses"] and
        results["conditions"]["without_noise"]["final_losses"]):

        comparison = independent_ttest(
            results["conditions"]["with_noise"]["final_losses"],
            results["conditions"]["without_noise"]["final_losses"]
        )
        results["comparison"] = comparison.to_dict()

    # Save final results
    with open(f"{output_dir}/final_results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)

    logger.info(f"\nResults saved to {output_dir}/")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Tinker-based noisy student training")
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--num-prompts", type=int, default=30)
    parser.add_argument("--output-dir", type=str, default="./outputs/tinker_noisy_student")
    parser.add_argument("--quick-test", action="store_true")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    if args.quick_test:
        args.n_seeds = 2
        args.max_steps = 10
        args.num_prompts = 10

    # Generate synthetic prompts
    from run_experiments import generate_synthetic_data
    from config import TaskType
    prompts = generate_synthetic_data(TaskType.CODE_GENERATION, args.num_prompts)

    results = run_noisy_student_experiment(
        unlabeled_prompts=prompts,
        n_seeds=args.n_seeds,
        max_steps=args.max_steps,
        output_dir=args.output_dir,
    )

    print(f"\nExperiment complete!")
    for condition, data in results["conditions"].items():
        if "statistics" in data:
            print(f"  {condition}: mean={data['statistics']['mean']:.4f}")
