"""
Student Trainer for Noisy Student Training.

Trains a student model on pseudo-labeled data with noise augmentation.
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Add parent for shared imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import StudentConfig, NoiseConfig, ExperimentConfig
from noise_augmentation import (
    NoiseAugmentor,
    GaussianNoiseModule,
    NoiseScheduler,
    apply_embedding_noise,
)
from teacher_ensemble import PseudoLabel

logger = logging.getLogger(__name__)


class PseudoLabelDataset(Dataset):
    """Dataset for pseudo-labeled examples."""

    def __init__(
        self,
        pseudo_labels: List[PseudoLabel],
        tokenizer,
        max_length: int = 512,
        augmentor: Optional[NoiseAugmentor] = None,
    ):
        self.pseudo_labels = pseudo_labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augmentor = augmentor

    def __len__(self):
        return len(self.pseudo_labels)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        pl = self.pseudo_labels[idx]

        prompt = pl.prompt
        label = pl.label
        confidence = pl.confidence

        # Apply augmentation
        if self.augmentor is not None:
            augmented = self.augmentor.augment(prompt, label)
            prompt = augmented["prompt"]
            label = augmented["label"]

        # Tokenize
        # Format: prompt + label for causal LM training
        full_text = f"{prompt}\n{label}"

        encoding = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Create labels (mask prompt tokens)
        prompt_encoding = self.tokenizer(
            prompt,
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
        )
        prompt_length = prompt_encoding["input_ids"].shape[1]

        labels = encoding["input_ids"].clone()
        labels[:, :prompt_length] = -100  # Mask prompt tokens

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": labels.squeeze(0),
            "confidence": torch.tensor(confidence),
        }


class StudentTrainer:
    """
    Trainer for the student model.

    Implements noisy student training with:
    - Noise augmentation on inputs
    - Optional LoRA fine-tuning
    - Confidence-weighted loss
    - Iterative training support
    """

    def __init__(
        self,
        config: ExperimentConfig,
        model=None,
        tokenizer=None,
    ):
        self.config = config
        self.student_config = config.student
        self.noise_config = config.noise

        self.model = model
        self.tokenizer = tokenizer

        self.augmentor = NoiseAugmentor(self.noise_config)
        self.noise_scheduler = None

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.history = []

    def load_model(self):
        """Load the student model and tokenizer."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info(f"Loading model: {self.student_config.model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.student_config.model_name,
            padding_side="left",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.student_config.model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )

        # Apply LoRA if configured
        if self.student_config.use_lora:
            self._apply_lora()

        self.model.to(self.device)
        logger.info(f"Model loaded on {self.device}")

    def _apply_lora(self):
        """Apply LoRA adapters to the model."""
        try:
            from peft import LoraConfig, get_peft_model, TaskType

            lora_config = LoraConfig(
                r=self.student_config.lora_r,
                lora_alpha=self.student_config.lora_alpha,
                lora_dropout=self.student_config.lora_dropout,
                task_type=TaskType.CAUSAL_LM,
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            )

            self.model = get_peft_model(self.model, lora_config)
            logger.info("LoRA adapters applied")
            self.model.print_trainable_parameters()

        except ImportError:
            logger.warning("PEFT not available, training full model")

    def prepare_dataloader(
        self,
        pseudo_labels: List[PseudoLabel],
        shuffle: bool = True,
    ) -> DataLoader:
        """Create dataloader from pseudo-labels."""
        dataset = PseudoLabelDataset(
            pseudo_labels=pseudo_labels,
            tokenizer=self.tokenizer,
            max_length=self.student_config.max_length,
            augmentor=self.augmentor,
        )

        return DataLoader(
            dataset,
            batch_size=self.student_config.batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=True if torch.cuda.is_available() else False,
        )

    def train(
        self,
        pseudo_labels: List[PseudoLabel],
        eval_labels: Optional[List[PseudoLabel]] = None,
        iteration: int = 0,
    ) -> Dict[str, Any]:
        """
        Train the student model on pseudo-labeled data.

        Args:
            pseudo_labels: Training pseudo-labels
            eval_labels: Optional evaluation pseudo-labels
            iteration: Current iteration number (for iterative training)

        Returns:
            Training history and metrics
        """
        logger.info(f"Starting training iteration {iteration}")
        logger.info(f"Training samples: {len(pseudo_labels)}")

        # Prepare data
        train_loader = self.prepare_dataloader(pseudo_labels, shuffle=True)
        eval_loader = None
        if eval_labels:
            eval_loader = self.prepare_dataloader(eval_labels, shuffle=False)

        # Setup optimizer
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.student_config.learning_rate,
            weight_decay=self.student_config.weight_decay,
        )

        # Learning rate scheduler
        total_steps = (
            len(train_loader)
            // self.student_config.gradient_accumulation_steps
            * self.student_config.num_epochs
        )
        warmup_steps = int(total_steps * self.student_config.warmup_ratio)

        from transformers import get_linear_schedule_with_warmup
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        # Noise scheduler
        self.noise_scheduler = NoiseScheduler(
            initial_noise=0.1,
            final_noise=0.05,
            schedule="cosine",
            total_steps=total_steps,
        )

        # Training loop
        self.model.train()
        iteration_history = []

        for epoch in range(self.student_config.num_epochs):
            self.current_epoch = epoch
            epoch_loss = 0.0
            epoch_steps = 0

            progress_bar = tqdm(
                train_loader,
                desc=f"Epoch {epoch + 1}/{self.student_config.num_epochs}",
            )

            optimizer.zero_grad()

            for step, batch in enumerate(progress_bar):
                loss, metrics = self._train_step(batch, optimizer, scheduler)

                epoch_loss += loss
                epoch_steps += 1

                # Gradient accumulation
                if (step + 1) % self.student_config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    self.global_step += 1
                    self.noise_scheduler.step()

                progress_bar.set_postfix({
                    "loss": f"{loss:.4f}",
                    "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                })

            avg_loss = epoch_loss / epoch_steps

            # Evaluation
            eval_metrics = {}
            if eval_loader:
                eval_metrics = self._evaluate(eval_loader)

            epoch_metrics = {
                "epoch": epoch,
                "iteration": iteration,
                "train_loss": avg_loss,
                **eval_metrics,
            }
            iteration_history.append(epoch_metrics)

            logger.info(
                f"Epoch {epoch + 1}: loss={avg_loss:.4f}, "
                f"eval_loss={eval_metrics.get('eval_loss', 'N/A')}"
            )

        self.history.extend(iteration_history)

        return {
            "iteration": iteration,
            "history": iteration_history,
            "final_loss": iteration_history[-1]["train_loss"],
        }

    def _train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        scheduler,
    ) -> Tuple[float, Dict]:
        """Single training step."""
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        labels = batch["labels"].to(self.device)
        confidence = batch["confidence"].to(self.device)

        # Forward pass
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

        # Get per-example loss for confidence weighting
        # outputs.loss is already mean-reduced, so we need to compute per-example
        logits = outputs.logits
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        # Compute per-example loss
        loss_fct = nn.CrossEntropyLoss(reduction='none', ignore_index=-100)
        per_token_loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )
        per_token_loss = per_token_loss.view(labels.size(0), -1)

        # Average across tokens for each example, then weight by confidence
        per_example_loss = per_token_loss.sum(dim=1) / (shift_labels != -100).sum(dim=1).float().clamp(min=1)
        weighted_loss = (per_example_loss * confidence).mean()

        # Backward pass (accumulate gradients)
        scaled_loss = weighted_loss / self.student_config.gradient_accumulation_steps
        scaled_loss.backward()

        return weighted_loss.item(), {"loss": weighted_loss.item()}

    def _evaluate(self, eval_loader: DataLoader) -> Dict[str, float]:
        """Evaluate on held-out data."""
        self.model.eval()
        total_loss = 0.0
        total_steps = 0

        with torch.no_grad():
            for batch in eval_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )

                total_loss += outputs.loss.item()
                total_steps += 1

        self.model.train()

        return {
            "eval_loss": total_loss / total_steps if total_steps > 0 else 0.0,
        }

    def generate(
        self,
        prompts: List[str],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
    ) -> List[str]:
        """Generate outputs for evaluation."""
        self.model.eval()
        outputs = []

        with torch.no_grad():
            for prompt in prompts:
                inputs = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.student_config.max_length,
                ).to(self.device)

                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

                output = self.tokenizer.decode(
                    generated[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                )
                outputs.append(output)

        self.model.train()
        return outputs

    def save_checkpoint(self, path: str, iteration: int):
        """Save model checkpoint."""
        os.makedirs(path, exist_ok=True)

        # Save model
        self.model.save_pretrained(f"{path}/model")
        self.tokenizer.save_pretrained(f"{path}/model")

        # Save training state
        state = {
            "iteration": iteration,
            "global_step": self.global_step,
            "history": self.history,
            "config": asdict(self.config) if hasattr(self.config, "__dataclass_fields__") else {},
        }
        with open(f"{path}/training_state.json", "w") as f:
            json.dump(state, f, indent=2, default=str)

        logger.info(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model = AutoModelForCausalLM.from_pretrained(f"{path}/model")
        self.tokenizer = AutoTokenizer.from_pretrained(f"{path}/model")

        # Load training state
        with open(f"{path}/training_state.json") as f:
            state = json.load(f)

        self.global_step = state.get("global_step", 0)
        self.history = state.get("history", [])

        if self.student_config.use_lora:
            self._apply_lora()

        self.model.to(self.device)
        logger.info(f"Loaded checkpoint from {path}")


class IterativeTrainer:
    """
    Orchestrates iterative noisy student training.

    Each iteration:
    1. Uses current student as teacher (or external teachers)
    2. Generates new pseudo-labels
    3. Trains student on pseudo-labels with noise
    4. Student becomes teacher for next iteration
    """

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.iteration_config = config.iteration
        self.student_trainer = StudentTrainer(config)

    def run(
        self,
        unlabeled_data: List[str],
        initial_pseudo_labels: Optional[List[PseudoLabel]] = None,
    ) -> Dict[str, Any]:
        """
        Run iterative training.

        Args:
            unlabeled_data: Unlabeled prompts to pseudo-label
            initial_pseudo_labels: Optional initial pseudo-labels

        Returns:
            Training results across all iterations
        """
        # Load model
        self.student_trainer.load_model()

        all_results = {
            "config": asdict(self.config),
            "iterations": [],
        }

        pseudo_labels = initial_pseudo_labels or []
        current_data = unlabeled_data

        for iteration in range(self.iteration_config.num_iterations):
            logger.info(f"\n{'='*60}")
            logger.info(f"ITERATION {iteration + 1}/{self.iteration_config.num_iterations}")
            logger.info(f"{'='*60}")

            # Generate pseudo-labels if needed
            if not pseudo_labels or self.iteration_config.student_becomes_teacher:
                logger.info("Generating pseudo-labels...")
                pseudo_labels = self._generate_pseudo_labels(current_data, iteration)

            # Filter by confidence
            if self.iteration_config.filter_by_confidence:
                original_count = len(pseudo_labels)
                pseudo_labels = [
                    pl for pl in pseudo_labels
                    if pl.confidence >= self.iteration_config.min_confidence
                ]
                logger.info(f"Filtered: {original_count} -> {len(pseudo_labels)} pseudo-labels")

            # Train student
            train_result = self.student_trainer.train(
                pseudo_labels=pseudo_labels,
                iteration=iteration,
            )

            # Save checkpoint
            if self.config.save_checkpoints:
                self.student_trainer.save_checkpoint(
                    f"{self.config.output_dir}/checkpoints/iter_{iteration}",
                    iteration,
                )

            # Record results
            all_results["iterations"].append({
                "iteration": iteration,
                "num_pseudo_labels": len(pseudo_labels),
                "train_result": train_result,
            })

            # Increase data for next iteration
            if self.iteration_config.increase_data_each_iteration:
                additional = int(len(current_data) * (self.iteration_config.data_multiplier - 1))
                # In practice, would sample more unlabeled data
                # For now, just repeat some examples
                current_data = current_data + current_data[:additional]

        # Save final results
        os.makedirs(self.config.output_dir, exist_ok=True)
        with open(f"{self.config.output_dir}/training_results.json", "w") as f:
            json.dump(all_results, f, indent=2, default=str)

        return all_results

    def _generate_pseudo_labels(
        self,
        prompts: List[str],
        iteration: int,
    ) -> List[PseudoLabel]:
        """Generate pseudo-labels using current student as teacher."""
        if iteration == 0 or not self.iteration_config.student_becomes_teacher:
            # Use external teacher ensemble
            from teacher_ensemble import TeacherEnsemble
            ensemble = TeacherEnsemble(self.config.teacher, self.config.task_type)
            return ensemble.generate_pseudo_labels_sync(prompts)
        else:
            # Use student as teacher
            pseudo_labels = []
            outputs = self.student_trainer.generate(prompts)

            for prompt, output in zip(prompts, outputs):
                # Simple confidence based on length/coherence heuristics
                confidence = min(1.0, len(output.split()) / 50) * 0.8 + 0.2

                pseudo_labels.append(PseudoLabel(
                    prompt=prompt,
                    label=output,
                    confidence=confidence,
                    agreement=1.0,  # Single model
                    teacher_outputs={"student": [output]},
                ))

            return pseudo_labels
