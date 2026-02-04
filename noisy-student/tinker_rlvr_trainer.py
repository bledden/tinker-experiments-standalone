"""
Tinker RLVR (Reinforcement Learning with Verifiable Rewards) Trainer.

This module implements the core training loop for the V2 Noisy Student experiment,
using the Tinker SDK for distributed RL training with verifiable rewards.

Key components:
1. TinkerRLVRTrainer - RL training with code execution / math verification rewards
2. CodeExecutionReward - Verifiable reward function for code generation
3. MathVerificationReward - Verifiable reward function for math reasoning

Based on:
- TTRL: Test-Time Reinforcement Learning (arXiv:2504.16084)
- RLVR: Reinforcement Learning with Verifiable Rewards (arXiv:2506.14245)
- Thinking Machines Lab Noisy Student Proposal

See: EXPERIMENT_V2_DESIGN.md for full experiment specification.
"""

import os
# Suppress HuggingFace tokenizers parallelism warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import json
import logging
import random
import subprocess
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime
from collections import Counter
import numpy as np
import torch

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

from data_utils import Example, Dataset, ConsensusLabeler
from benchmarks import extract_answer

logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class RLVRConfig:
    """Configuration for RLVR training."""
    # Model settings
    # Using 30B-A3B MoE model for better code generation capability
    # The 4B model only achieved 7.5% pseudo-label rate (9/120 problems)
    model_name: str = "Qwen/Qwen3-30B-A3B-Instruct-2507"
    lora_rank: int = 32
    learning_rate: float = 5e-6  # More conservative for RL (was 1e-5) to prevent overfitting
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.01  # Regularization to prevent overfitting

    # RL settings
    loss_fn: str = "importance_sampling"  # or "ppo", "cispo"
    temperature: float = 0.7
    max_tokens: int = 512
    max_grad_norm: float = 1.0  # Gradient clipping for RL stability

    # Training settings
    steps_per_iteration: int = 500
    batch_size: int = 8
    eval_every: int = 25  # More frequent eval to catch overfitting early (was 50)

    # Consensus labeling - lowered thresholds to get more pseudo-labels
    n_consensus_samples: int = 8
    confidence_threshold: float = 0.25  # Lowered from 0.6 - was filtering out too many labels

    # Self-training
    n_iterations: int = 3
    relabel_each_iteration: bool = True

    # Reward settings
    reward_type: str = "code"  # or "math"
    partial_reward: bool = False  # Give partial credit for partial pass

    # Early stopping to prevent overfitting
    patience: int = 5  # Stop if eval doesn't improve for this many evals
    min_improvement: float = 0.01  # Minimum improvement to reset patience


@dataclass
class TrainingState:
    """Track training state across iterations."""
    iteration: int = 0
    global_step: int = 0
    best_eval_score: float = 0.0
    metrics_history: List[Dict] = field(default_factory=list)
    pseudo_label_stats: List[Dict] = field(default_factory=list)
    # Early stopping tracking
    evals_without_improvement: int = 0
    should_stop_early: bool = False


# =============================================================================
# SAFE CODE EXECUTION
# =============================================================================

def run_code_in_subprocess(code: str, timeout: float = 5.0) -> Tuple[bool, str]:
    """
    Execute Python code safely in a subprocess.

    Returns:
        (success, output_or_error)
    """
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(code)
        temp_path = f.name

    try:
        result = subprocess.run(
            [sys.executable, temp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        if result.returncode == 0:
            return True, result.stdout
        else:
            return False, result.stderr

    except subprocess.TimeoutExpired:
        return False, "Timeout"
    except Exception as e:
        return False, str(e)
    finally:
        os.unlink(temp_path)


# =============================================================================
# VERIFIABLE REWARD FUNCTIONS
# =============================================================================

class VerifiableReward:
    """Base class for verifiable reward functions."""

    def __call__(self, prompt: str, response: str, problem: Dict) -> float:
        """Compute reward for a response."""
        raise NotImplementedError

    def verify(self, prompt: str, response: str, problem: Dict) -> bool:
        """Binary verification (for consensus labeling)."""
        return self(prompt, response, problem) > 0.5


class CodeExecutionReward(VerifiableReward):
    """
    Reward function based on code execution against test cases.

    Returns 1.0 if all tests pass, 0.0 otherwise.
    Uses subprocess for safe execution.
    """

    def __init__(
        self,
        timeout: float = 5.0,
        partial_credit: bool = False,
    ):
        self.timeout = timeout
        self.partial_credit = partial_credit

    def __call__(self, prompt: str, response: str, problem: Dict) -> float:
        """Execute code and return reward."""
        # Extract code from response (handle markdown code blocks)
        code = self._extract_code(response)

        if not code:
            return 0.0

        # Get test cases
        test_code = problem.get("test", problem.get("test_code", ""))
        if not test_code:
            logger.warning("No test code found in problem")
            return 0.0

        # Combine code with tests
        full_code = f"{code}\n\n{test_code}"

        # Run in subprocess for safety
        success, output = run_code_in_subprocess(full_code, self.timeout)

        if success:
            return 1.0
        else:
            logger.debug(f"Code execution failed: {output}")
            return 0.0

    def _extract_code(self, response: str) -> str:
        """Extract Python code from response."""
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

    def verify(self, prompt: str, response: str, problem: Dict) -> bool:
        """Binary verification for consensus."""
        return self(prompt, response, problem) == 1.0


class MathVerificationReward(VerifiableReward):
    """
    Reward function based on final answer verification.

    Returns 1.0 if extracted answer matches ground truth, 0.0 otherwise.
    """

    def __init__(self, normalize: bool = True):
        self.normalize = normalize

    def __call__(self, prompt: str, response: str, problem: Dict) -> float:
        """Verify math answer."""
        # Extract answer from response
        predicted = extract_answer(response)
        expected = problem.get("answer", problem.get("expected", ""))

        if predicted is None or expected is None:
            return 0.0

        # Normalize and compare
        if self.normalize:
            predicted = self._normalize(str(predicted))
            expected = self._normalize(str(expected))

        return 1.0 if predicted == expected else 0.0

    def _normalize(self, answer: str) -> str:
        """Normalize answer for comparison."""
        answer = str(answer).strip().lower()
        # Remove common formatting
        answer = answer.replace(" ", "")
        answer = answer.replace(",", "")
        # Handle common math formats
        if answer.startswith("$"):
            answer = answer[1:]
        if answer.endswith("$"):
            answer = answer[:-1]
        return answer


# =============================================================================
# TINKER RLVR TRAINER
# =============================================================================

class TinkerRLVRTrainer:
    """
    RLVR trainer using Tinker SDK.

    This trainer:
    1. Samples responses from the model
    2. Computes verifiable rewards (code execution / math verification)
    3. Updates the model using policy gradient via Tinker's RL loss functions
    """

    def __init__(
        self,
        config: RLVRConfig,
        reward_fn: Optional[VerifiableReward] = None,
    ):
        self.config = config

        # Initialize reward function
        if reward_fn is not None:
            self.reward_fn = reward_fn
        elif config.reward_type == "code":
            self.reward_fn = CodeExecutionReward(partial_credit=config.partial_reward)
        elif config.reward_type == "math":
            self.reward_fn = MathVerificationReward()
        else:
            raise ValueError(f"Unknown reward type: {config.reward_type}")

        # Tinker clients (initialized lazily)
        self._service_client = None
        self._training_client = None
        self._sampling_client = None
        self._tokenizer = None
        self._renderer = None

        # Training state
        self.state = TrainingState()
        self._wandb_run = None

        # Running baseline for REINFORCE
        self._baseline = 0.0
        self._baseline_momentum = 0.99

    def _init_tinker(self):
        """Initialize Tinker SDK clients."""
        if self._training_client is not None:
            return

        try:
            import tinker
            from tinker import types
            from tinker_cookbook.tokenizer_utils import get_tokenizer
            from tinker_cookbook.renderers import get_renderer
        except ImportError as e:
            raise ImportError(f"tinker and tinker-cookbook required: {e}")

        logger.info("Initializing Tinker training session...")
        logger.info(f"  Model: {self.config.model_name}")
        logger.info(f"  LoRA rank: {self.config.lora_rank}")

        # Detect renderer
        if "llama" in self.config.model_name.lower():
            renderer_name = "llama3"
        elif "qwen" in self.config.model_name.lower():
            renderer_name = "qwen3"
        else:
            renderer_name = "role_colon"

        self._tokenizer = get_tokenizer(self.config.model_name)
        self._renderer = get_renderer(renderer_name, self._tokenizer)

        # Create service client
        self._service_client = tinker.ServiceClient()

        # Create training client with LoRA
        self._training_client = self._service_client.create_lora_training_client(
            base_model=self.config.model_name,
            rank=self.config.lora_rank,
        )

        # Create sampling client (shares weights with training client)
        # Use longer timeout (1200s) and retry logic to handle slow checkpoint saves
        max_retries = 3
        for attempt in range(max_retries):
            try:
                self._sampling_client = self._training_client.save_weights_and_get_sampling_client(
                    name="init", timeout=1200.0
                )
                break
            except TimeoutError as e:
                if attempt < max_retries - 1:
                    logger.warning(f"Timeout on init save_weights (attempt {attempt + 1}/{max_retries}), retrying...")
                    import time
                    time.sleep(30)
                else:
                    raise

        logger.info("Tinker clients initialized successfully")

    def _init_wandb(self, run_name: str = None):
        """Initialize wandb for experiment tracking."""
        if not WANDB_AVAILABLE:
            logger.info("wandb not available, skipping initialization")
            return

        try:
            run_name = run_name or f"rlvr_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self._wandb_run = wandb.init(
                project="noisy-student-v2",
                name=run_name,
                config={
                    "model": self.config.model_name,
                    "lora_rank": self.config.lora_rank,
                    "learning_rate": self.config.learning_rate,
                    "loss_fn": self.config.loss_fn,
                    "temperature": self.config.temperature,
                    "reward_type": self.config.reward_type,
                    "n_consensus_samples": self.config.n_consensus_samples,
                    "confidence_threshold": self.config.confidence_threshold,
                    "n_iterations": self.config.n_iterations,
                },
            )
            logger.info(f"wandb initialized: {wandb.run.url}")
        except Exception as e:
            logger.warning(f"Failed to initialize wandb: {e}")
            self._wandb_run = None

    def _build_generation_prompt(self, prompt: str):
        """Build a generation prompt using the renderer."""
        messages = [{"role": "user", "content": prompt}]
        return self._renderer.build_generation_prompt(messages)

    def _build_supervised_example(self, prompt: str, response: str):
        """Build a supervised training example using the renderer."""
        import torch
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
        model_input, weights = self._renderer.build_supervised_example(messages)
        return model_input, weights

    def sample(
        self,
        prompt: str,
        n_samples: int = 1,
        return_logprobs: bool = True,
    ) -> List[Dict[str, Any]]:
        """Sample responses from the model."""
        self._init_tinker()

        import tinker
        from tinker import types
        import time

        # Build generation prompt using renderer
        model_input = self._build_generation_prompt(prompt)

        # Get prompt tokens from model_input
        prompt_tokens = list(model_input.to_ints())

        # Batch all samples in a single API call for efficiency
        # Previously: 8 sequential calls. Now: 1 call with num_samples=8.
        max_retries = 5
        base_delay = 30  # seconds
        sample_result = None

        for attempt in range(max_retries):
            try:
                sample_result = self._sampling_client.sample(
                    prompt=model_input,
                    sampling_params=tinker.SamplingParams(
                        max_tokens=self.config.max_tokens,
                        temperature=max(self.config.temperature, 0.01),
                    ),
                    num_samples=n_samples,
                ).result(timeout=300.0)  # 5 min timeout to prevent indefinite hangs
                break  # Success, exit retry loop
            except Exception as e:
                error_str = str(e)
                # Retry on transient errors (no workers, connection issues, timeouts)
                is_retryable = any(x in error_str.lower() for x in [
                    "no workers available", "connection", "timeout", "unavailable"
                ])
                if is_retryable and attempt < max_retries - 1:
                    delay = base_delay * (2 ** attempt)  # Exponential backoff
                    logger.warning(f"Sample failed (attempt {attempt + 1}/{max_retries}): {error_str[:100]}. Retrying in {delay}s...")
                    time.sleep(delay)
                else:
                    raise  # Non-retryable or exhausted retries

        if sample_result is None or not sample_result.sequences:
            return []

        results = []
        for seq in sample_result.sequences:
            response_tokens = list(seq.tokens)
            response = self._tokenizer.decode(response_tokens)

            result = {
                "response": response,
                "tokens": response_tokens,
                "prompt_tokens": prompt_tokens,
            }

            if return_logprobs and seq.logprobs:
                result["logprobs"] = list(seq.logprobs)

            results.append(result)

        return results

    def train_step(
        self,
        problems: List[Dict],
    ) -> Dict[str, float]:
        """
        Perform a single RL training step.

        1. Sample responses for each problem
        2. Compute rewards via verification
        3. Update model with policy gradient
        """
        self._init_tinker()

        import tinker
        from tinker import types

        rewards = []
        all_data = []

        for problem in problems:
            prompt = problem.get("prompt", problem.get("question", ""))

            # Sample response
            samples = self.sample(prompt, n_samples=1, return_logprobs=True)
            sample = samples[0]

            # Compute reward
            reward = self.reward_fn(prompt, sample["response"], problem)
            rewards.append(reward)

            # Compute advantage (reward - baseline)
            advantage = reward - self._baseline

            # Update baseline
            self._baseline = (
                self._baseline_momentum * self._baseline +
                (1 - self._baseline_momentum) * reward
            )

            # Create training datum
            full_tokens = sample["prompt_tokens"] + sample["tokens"]
            prompt_len = len(sample["prompt_tokens"])
            response_len = len(sample["tokens"])

            # Weights/advantages: 0 for prompt, advantage for response tokens
            weights = (
                [0.0] * prompt_len +
                [advantage] * response_len
            )

            # Mask: 0 for prompt tokens (don't train), 1 for response tokens (train)
            mask = [0.0] * prompt_len + [1.0] * response_len

            # Log probs (use zeros for prompt if not available)
            if "logprobs" in sample:
                logprobs = [0.0] * prompt_len + sample["logprobs"]
            else:
                logprobs = [0.0] * len(full_tokens)

            all_data.append({
                "tokens": full_tokens,
                "weights": weights,
                "logprobs": logprobs,
                "mask": mask,
                "advantage": advantage,
            })

        # Debug: Log advantage stats before creating datums
        if self.state.global_step % 10 == 0:
            all_advantages = [d["advantage"] for d in all_data]
            logger.info(f"[DEBUG] Advantages: {all_advantages}, baseline: {self._baseline}")

        # Batch training update
        datums = []
        for data in all_data:
            # Language model training uses shifted sequences:
            # - model_input = tokens[:-1] (predict next token)
            # - target_tokens = tokens[1:] (ground truth for next token)
            # All other arrays (logprobs, advantages, mask) also shift by 1
            input_tokens = data["tokens"][:-1]
            target_tokens = data["tokens"][1:]
            logprobs = data["logprobs"][1:]  # Shift to align with targets
            advantages = data["weights"][1:]  # Shift to align with targets

            # importance_sampling loss only accepts: target_tokens, logprobs, advantages
            # The "mask" is implicit - prompt tokens have advantage=0, so no gradient
            datum = tinker.Datum(
                model_input=types.ModelInput.from_ints(input_tokens),
                loss_fn_inputs={
                    "target_tokens": types.TensorData.from_torch(torch.tensor(target_tokens)),
                    "logprobs": types.TensorData.from_torch(torch.tensor(logprobs, dtype=torch.float32)),
                    "advantages": types.TensorData.from_torch(torch.tensor(advantages, dtype=torch.float32)),
                }
            )
            datums.append(datum)

        # Forward-backward pass
        fwd_bwd_future = self._training_client.forward_backward(
            datums, loss_fn=self.config.loss_fn
        )
        # Use weight decay for regularization to prevent overfitting
        optim_future = self._training_client.optim_step(
            types.AdamParams(
                learning_rate=self.config.learning_rate,
                beta1=self.config.beta1,
                beta2=self.config.beta2,
                weight_decay=self.config.weight_decay,  # Added regularization
            )
        )

        fwd_bwd_result = fwd_bwd_future.result()
        optim_result = optim_future.result()

        # Debug: Log what's in the forward_backward result
        if self.state.global_step % 10 == 0:
            logger.info(f"[DEBUG] fwd_bwd_result.metrics: {fwd_bwd_result.metrics}")
            logger.info(f"[DEBUG] fwd_bwd_result.loss_fn_output_type: {fwd_bwd_result.loss_fn_output_type}")
            if fwd_bwd_result.loss_fn_outputs:
                for i, output in enumerate(fwd_bwd_result.loss_fn_outputs[:2]):  # First 2 outputs
                    logger.info(f"[DEBUG] loss_fn_outputs[{i}] keys: {list(output.keys())}")

        # Refresh sampling client to use updated weights
        # This is critical for RL - we need to sample from the current policy
        # Use longer timeout (1200s) and retry logic to handle slow checkpoint saves
        max_retries = 3
        for attempt in range(max_retries):
            try:
                self._sampling_client = self._training_client.save_weights_and_get_sampling_client(
                    name=f"step_{self.state.global_step}", timeout=1200.0
                )
                break
            except TimeoutError as e:
                if attempt < max_retries - 1:
                    logger.warning(f"Timeout on save_weights (attempt {attempt + 1}/{max_retries}), retrying...")
                    import time
                    time.sleep(30)  # Wait 30s before retry
                else:
                    raise

        # Update state
        self.state.global_step += 1

        # Compute metrics - use loss:sum pattern for proper Tinker SDK metrics
        raw_metrics = fwd_bwd_result.metrics
        loss = raw_metrics.get("loss:sum", raw_metrics.get("loss:mean", raw_metrics.get("loss", 0.0)))
        metrics = {
            "step": self.state.global_step,
            "loss": loss,
            "reward_mean": np.mean(rewards),
            "reward_std": np.std(rewards),
            "reward_max": np.max(rewards),
            "pass_rate": np.mean([r > 0 for r in rewards]),
            "baseline": self._baseline,
        }

        self.state.metrics_history.append(metrics)

        # Log to wandb
        if self._wandb_run:
            wandb.log({
                "train/loss": metrics["loss"],
                "train/reward_mean": metrics["reward_mean"],
                "train/pass_rate": metrics["pass_rate"],
                "train/baseline": metrics["baseline"],
                "train/step": metrics["step"],
            })

        return metrics

    def evaluate(
        self,
        problems: List[Dict],
        n_samples: int = 1,
    ) -> Dict[str, float]:
        """Evaluate model on a set of problems."""
        self._init_tinker()

        correct = 0
        total = len(problems)

        for problem in problems:
            prompt = problem.get("prompt", problem.get("question", ""))

            # Sample with temperature 0 for deterministic eval
            old_temp = self.config.temperature
            self.config.temperature = 0.01
            samples = self.sample(prompt, n_samples=n_samples)
            self.config.temperature = old_temp

            # Check if any sample is correct (pass@k)
            for sample in samples:
                if self.reward_fn.verify(prompt, sample["response"], problem):
                    correct += 1
                    break

        pass_at_k = correct / total if total > 0 else 0.0

        metrics = {
            f"pass@{n_samples}": pass_at_k,
            "correct": correct,
            "total": total,
        }

        # Log to wandb
        if self._wandb_run:
            wandb.log({
                f"eval/pass@{n_samples}": pass_at_k,
                "eval/step": self.state.global_step,
            })

        return metrics

    def train(
        self,
        train_problems: List[Dict],
        eval_problems: Optional[List[Dict]] = None,
        n_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Train for a specified number of steps with early stopping.

        Args:
            train_problems: List of training problems
            eval_problems: Optional evaluation problems
            n_steps: Number of steps (defaults to config.steps_per_iteration)

        Returns:
            Training metrics including early stopping info
        """
        self._init_tinker()

        n_steps = n_steps or self.config.steps_per_iteration
        batch_size = self.config.batch_size

        # Reset early stopping state for this training run
        self.state.evals_without_improvement = 0
        self.state.should_stop_early = False
        best_eval_this_run = 0.0
        stopped_early_at = None

        logger.info(f"Training for {n_steps} steps on {len(train_problems)} problems")
        logger.info(f"Early stopping: patience={self.config.patience}, min_improvement={self.config.min_improvement}")

        for step in range(n_steps):
            # Check early stopping
            if self.state.should_stop_early:
                stopped_early_at = step
                logger.warning(f"Early stopping triggered at step {step}")
                break

            # Sample batch
            batch = random.sample(
                train_problems,
                min(batch_size, len(train_problems))
            )

            # Train step
            metrics = self.train_step(batch)

            if step % 10 == 0:
                logger.info(
                    f"Step {step}/{n_steps}: "
                    f"loss={metrics['loss']:.4f}, "
                    f"reward={metrics['reward_mean']:.4f}, "
                    f"pass_rate={metrics['pass_rate']:.2%}"
                )

            # Periodic evaluation with early stopping check
            if eval_problems and step % self.config.eval_every == 0 and step > 0:
                eval_metrics = self.evaluate(eval_problems)
                current_score = eval_metrics.get('pass@1', 0)
                logger.info(f"  Eval pass@1: {current_score:.2%} (best: {best_eval_this_run:.2%})")

                # Check for improvement
                if current_score > best_eval_this_run + self.config.min_improvement:
                    best_eval_this_run = current_score
                    self.state.evals_without_improvement = 0
                    logger.info(f"  New best! Resetting patience counter.")
                else:
                    self.state.evals_without_improvement += 1
                    logger.info(f"  No improvement ({self.state.evals_without_improvement}/{self.config.patience})")

                    if self.state.evals_without_improvement >= self.config.patience:
                        self.state.should_stop_early = True
                        logger.warning(f"  Patience exhausted - will stop at next step")

                # Track global best for potential model saving
                if current_score > self.state.best_eval_score:
                    self.state.best_eval_score = current_score

        # Final evaluation
        actual_steps = stopped_early_at if stopped_early_at else n_steps
        final_metrics = {
            "train_steps": actual_steps,
            "stopped_early": stopped_early_at is not None,
            "best_eval_this_run": best_eval_this_run,
        }
        if eval_problems:
            final_metrics.update(self.evaluate(eval_problems))

        return final_metrics

    def refresh_sampling_client(self):
        """Refresh sampling client to use updated weights."""
        if self._training_client is None:
            return

        # Use longer timeout (1200s) and retry logic to handle slow checkpoint saves
        max_retries = 3
        for attempt in range(max_retries):
            try:
                self._sampling_client = self._training_client.save_weights_and_get_sampling_client(
                    name=f"refresh_{self.state.global_step}", timeout=1200.0
                )
                break
            except TimeoutError as e:
                if attempt < max_retries - 1:
                    logger.warning(f"Timeout on refresh save_weights (attempt {attempt + 1}/{max_retries}), retrying...")
                    import time
                    time.sleep(30)
                else:
                    raise
        logger.info("Refreshed sampling client with updated weights")

    def close(self):
        """Clean up resources."""
        if self._wandb_run:
            wandb.finish()

        # Tinker clients are cleaned up automatically


# =============================================================================
# CONSENSUS LABELER FOR RLVR
# =============================================================================

class RLVRConsensusLabeler:
    """
    Consensus labeler using verification for RLVR.

    Samples multiple responses, verifies each, and returns
    consensus from verified-correct responses.

    Note: min_verified=1 means we accept any problem where at least one
    sample passes verification. This is intentional for RLVR because
    verified rewards are binary ground truth - if code passes tests,
    it's a valid solution regardless of how many other samples also passed.
    """

    def __init__(
        self,
        trainer: TinkerRLVRTrainer,
        n_samples: int = 8,
        min_verified: int = 1,  # Lowered from 4 - accept any verified solution
    ):
        self.trainer = trainer
        self.n_samples = n_samples
        self.min_verified = min_verified

    def label_problem(
        self,
        problem: Dict,
    ) -> Optional[Tuple[str, float]]:
        """
        Generate consensus label for a problem.

        Returns:
            (consensus_response, confidence) or None if low confidence
        """
        prompt = problem.get("prompt", problem.get("question", ""))

        # Sample multiple responses
        samples = self.trainer.sample(prompt, n_samples=self.n_samples)

        # Verify each sample
        verified = []
        for sample in samples:
            if self.trainer.reward_fn.verify(prompt, sample["response"], problem):
                verified.append(sample["response"])

        # Check confidence threshold
        if len(verified) < self.min_verified:
            return None

        # Majority vote among verified responses
        if len(verified) == 1:
            return verified[0], len(verified) / self.n_samples

        # For code, take first verified (they should all be equivalent)
        # For math, could do answer-level majority voting
        consensus = verified[0]
        confidence = len(verified) / self.n_samples

        return consensus, confidence

    def label_dataset(
        self,
        problems: List[Dict],
        min_confidence: float = 0.5,
    ) -> Tuple[List[Dict], Dict]:
        """
        Label a dataset of problems.

        Returns:
            (labeled_problems, stats)
        """
        import signal

        labeled = []
        stats = {
            "total": len(problems),
            "labeled": 0,
            "skipped_low_confidence": 0,
            "skipped_timeout": 0,
            "avg_confidence": 0.0,
        }

        confidences = []

        for i, problem in enumerate(problems):
            # Progress logging every 50 problems
            if i % 50 == 0:
                logger.info(f"Pseudo-labeling progress: {i}/{len(problems)} "
                           f"({stats['labeled']} labeled, {stats['skipped_timeout']} timeouts)")

            # Per-problem timeout to prevent indefinite hangs
            try:
                result = self.label_problem(problem)
            except Exception as e:
                logger.warning(f"Problem {i} failed: {str(e)[:100]}. Skipping.")
                stats["skipped_timeout"] += 1
                continue

            if result is None:
                stats["skipped_low_confidence"] += 1
                continue

            response, confidence = result

            if confidence < min_confidence:
                stats["skipped_low_confidence"] += 1
                continue

            # Create labeled problem
            labeled_problem = problem.copy()
            labeled_problem["pseudo_response"] = response
            labeled_problem["pseudo_confidence"] = confidence
            labeled.append(labeled_problem)

            stats["labeled"] += 1
            confidences.append(confidence)

        if confidences:
            stats["avg_confidence"] = np.mean(confidences)

        logger.info(
            f"Labeled {stats['labeled']}/{stats['total']} problems "
            f"(skipped {stats['skipped_low_confidence']} low confidence)"
        )

        return labeled, stats


if __name__ == "__main__":
    # Quick test
    logging.basicConfig(level=logging.INFO)

    config = RLVRConfig(
        model_name="Qwen/Qwen3-4B-Instruct-2507",
        reward_type="code",
    )

    trainer = TinkerRLVRTrainer(config)

    # Test with a simple problem
    test_problem = {
        "prompt": "Write a Python function called `add` that takes two numbers and returns their sum.",
        "test": "assert add(1, 2) == 3\nassert add(-1, 1) == 0\nassert add(0, 0) == 0",
    }

    print("Testing reward function...")

    # Test correct code
    correct_code = "def add(a, b):\n    return a + b"
    reward = trainer.reward_fn("", correct_code, test_problem)
    print(f"Correct code reward: {reward}")

    # Test incorrect code
    wrong_code = "def add(a, b):\n    return a - b"
    reward = trainer.reward_fn("", wrong_code, test_problem)
    print(f"Wrong code reward: {reward}")

    print("\nRLVR trainer initialized successfully!")
