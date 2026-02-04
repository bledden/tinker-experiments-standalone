"""
Noise Augmentation Strategies for Noisy Student Training.

Implements various noise injection methods to improve student generalization.
"""

import random
import torch
import torch.nn as nn
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass
import logging

from config import NoiseType, NoiseConfig

logger = logging.getLogger(__name__)


class NoiseAugmentor:
    """
    Apply noise augmentation to training data.

    Supports multiple noise types that can be combined.
    """

    def __init__(self, config: NoiseConfig):
        self.config = config
        self.augmentors: Dict[NoiseType, Callable] = {
            NoiseType.DROPOUT: self._apply_dropout,
            NoiseType.INPUT_DROPOUT: self._apply_input_dropout,
            NoiseType.LABEL_SMOOTHING: self._apply_label_smoothing,
            NoiseType.GAUSSIAN: self._apply_gaussian_noise,
            NoiseType.PARAPHRASE: self._apply_paraphrase,
            NoiseType.BACKTRANSLATION: self._apply_backtranslation,
        }

    def augment(
        self,
        prompt: str,
        label: str,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Apply configured noise augmentations.

        Returns dict with augmented prompt, label, and any additional tensors.
        """
        result = {
            "prompt": prompt,
            "label": label,
            "noise_applied": [],
        }

        for noise_type in self.config.noise_types:
            if noise_type in self.augmentors:
                result = self.augmentors[noise_type](result, **kwargs)
                result["noise_applied"].append(noise_type.value)

        return result

    def _apply_dropout(self, data: Dict, **kwargs) -> Dict:
        """
        Apply dropout (handled at model level).

        This just flags that dropout should be applied during training.
        """
        data["use_dropout"] = True
        data["dropout_rate"] = self.config.dropout_rate
        return data

    def _apply_input_dropout(self, data: Dict, **kwargs) -> Dict:
        """
        Apply token-level dropout to input.

        Randomly drops tokens from the input prompt.
        """
        prompt = data["prompt"]
        tokens = prompt.split()

        if len(tokens) <= 2:
            return data  # Don't drop if too short

        # Randomly drop tokens
        kept_tokens = []
        for token in tokens:
            if random.random() > self.config.input_dropout_rate:
                kept_tokens.append(token)

        # Ensure at least some tokens remain
        if len(kept_tokens) < max(2, len(tokens) // 2):
            kept_tokens = tokens[:len(tokens) // 2]

        data["prompt"] = " ".join(kept_tokens)
        data["original_prompt"] = prompt
        return data

    def _apply_label_smoothing(self, data: Dict, **kwargs) -> Dict:
        """
        Apply label smoothing (used during loss computation).
        """
        data["label_smoothing"] = self.config.label_smoothing
        return data

    def _apply_gaussian_noise(self, data: Dict, **kwargs) -> Dict:
        """
        Flag for adding Gaussian noise to embeddings.

        Actual noise injection happens in the training loop.
        """
        data["add_gaussian_noise"] = True
        data["gaussian_std"] = self.config.gaussian_std
        return data

    def _apply_paraphrase(self, data: Dict, **kwargs) -> Dict:
        """
        Paraphrase the input using rule-based methods.

        For simplicity, we use basic paraphrasing. Production would use
        a paraphrase model.
        """
        prompt = data["prompt"]

        # Simple paraphrasing rules
        paraphrases = [
            ("can you", "please"),
            ("I want to", "I need to"),
            ("how do I", "what's the way to"),
            ("write", "create"),
            ("make", "build"),
            ("should", "need to"),
        ]

        for old, new in paraphrases:
            if old.lower() in prompt.lower() and random.random() > 0.5:
                # Case-insensitive replacement
                import re
                prompt = re.sub(
                    re.escape(old),
                    new,
                    prompt,
                    flags=re.IGNORECASE,
                    count=1,
                )
                break

        data["prompt"] = prompt
        return data

    def _apply_backtranslation(self, data: Dict, **kwargs) -> Dict:
        """
        Apply backtranslation augmentation.

        Note: This requires a translation API (e.g., Tinker with translation model).
        Currently not implemented - raises NotImplementedError if used.

        To implement: Translate text to intermediate language and back to
        introduce paraphrasing while preserving meaning.
        """
        raise NotImplementedError(
            "Backtranslation augmentation requires a translation API. "
            "Use other noise types (DROPOUT, SYNONYM_REPLACEMENT, RANDOM_INSERTION) "
            "or implement backtranslation with a Tinker translation model."
        )


class GaussianNoiseModule(nn.Module):
    """
    Module to add Gaussian noise to embeddings during training.
    """

    def __init__(self, std: float = 0.1):
        super().__init__()
        self.std = std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.std > 0:
            noise = torch.randn_like(x) * self.std
            return x + noise
        return x


class StochasticDepth(nn.Module):
    """
    Stochastic depth: randomly drop entire layers during training.

    From "Deep Networks with Stochastic Depth" (Huang et al., 2016).
    """

    def __init__(self, drop_prob: float = 0.1):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        if self.training and self.drop_prob > 0:
            if random.random() < self.drop_prob:
                return residual  # Skip this layer
        return x + residual


class MixUp:
    """
    MixUp augmentation for text embeddings.

    Interpolates between two examples in embedding space.
    """

    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha

    def mix(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        y1: torch.Tensor,
        y2: torch.Tensor,
    ) -> tuple:
        """
        Mix two examples.

        Returns (mixed_x, mixed_y, lambda) where lambda is the mixing coefficient.
        """
        if self.alpha > 0:
            lam = random.betavariate(self.alpha, self.alpha)
        else:
            lam = 1.0

        lam = max(lam, 1 - lam)  # Ensure lambda >= 0.5

        mixed_x = lam * x1 + (1 - lam) * x2
        mixed_y = lam * y1 + (1 - lam) * y2

        return mixed_x, mixed_y, lam


class CutOut:
    """
    CutOut augmentation: zero out random spans of embeddings.

    Adapted from image CutOut for sequence models.
    """

    def __init__(self, cut_ratio: float = 0.1):
        self.cut_ratio = cut_ratio

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply cutout to sequence embeddings.

        x: (batch, seq_len, hidden_dim)
        """
        if x.dim() != 3:
            return x

        batch, seq_len, hidden = x.shape
        cut_len = int(seq_len * self.cut_ratio)

        if cut_len == 0:
            return x

        result = x.clone()

        for i in range(batch):
            start = random.randint(0, seq_len - cut_len)
            result[i, start:start + cut_len, :] = 0

        return result


class NoiseScheduler:
    """
    Schedule noise intensity during training.

    Can increase or decrease noise over training iterations.
    """

    def __init__(
        self,
        initial_noise: float = 0.1,
        final_noise: float = 0.05,
        schedule: str = "linear",  # "linear", "cosine", "constant"
        total_steps: int = 1000,
    ):
        self.initial_noise = initial_noise
        self.final_noise = final_noise
        self.schedule = schedule
        self.total_steps = total_steps
        self.current_step = 0

    def step(self):
        """Advance scheduler by one step."""
        self.current_step += 1

    def get_noise_level(self) -> float:
        """Get current noise level based on schedule."""
        if self.current_step >= self.total_steps:
            return self.final_noise

        progress = self.current_step / self.total_steps

        if self.schedule == "constant":
            return self.initial_noise

        elif self.schedule == "linear":
            return self.initial_noise + (self.final_noise - self.initial_noise) * progress

        elif self.schedule == "cosine":
            import math
            cosine_progress = 0.5 * (1 + math.cos(math.pi * (1 - progress)))
            return self.final_noise + (self.initial_noise - self.final_noise) * cosine_progress

        else:
            return self.initial_noise


def create_noisy_batch(
    prompts: List[str],
    labels: List[str],
    augmentor: NoiseAugmentor,
) -> List[Dict]:
    """
    Create a batch of noisy training examples.
    """
    batch = []
    for prompt, label in zip(prompts, labels):
        augmented = augmentor.augment(prompt, label)
        batch.append(augmented)
    return batch


def apply_embedding_noise(
    embeddings: torch.Tensor,
    noise_config: Dict[str, Any],
) -> torch.Tensor:
    """
    Apply noise to embeddings based on configuration.
    """
    if noise_config.get("add_gaussian_noise", False):
        std = noise_config.get("gaussian_std", 0.1)
        noise = torch.randn_like(embeddings) * std
        embeddings = embeddings + noise

    return embeddings
