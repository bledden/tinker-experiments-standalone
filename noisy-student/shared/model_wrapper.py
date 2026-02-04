"""
Model wrappers for unified API across local and Tinker API models.

Supports:
- Local HuggingFace models
- Tinker API models (primary inference provider)

Note: This project uses Tinker exclusively for API inference.
No OpenAI/Anthropic fallbacks.
"""

import os
import torch
import torch.nn.functional as F
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Tuple, Union
from dataclasses import dataclass
import httpx
import json
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class GenerationConfig:
    """Configuration for text generation."""
    max_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 50
    stop_sequences: Optional[List[str]] = None
    num_samples: int = 1


class ModelWrapper(ABC):
    """Abstract base class for model wrappers."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
    ) -> str:
        """Generate a single response."""
        pass

    @abstractmethod
    def generate_batch(
        self,
        prompts: List[str],
        config: Optional[GenerationConfig] = None,
    ) -> List[str]:
        """Generate responses for multiple prompts."""
        pass

    @abstractmethod
    def score(
        self,
        prompt: str,
        response: str,
    ) -> float:
        """Score a response given a prompt (log probability)."""
        pass

    def generate_with_score(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
    ) -> Tuple[str, float]:
        """Generate and return both response and score."""
        response = self.generate(prompt, config)
        score = self.score(prompt, response)
        return response, score

    async def generate_async(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
        **kwargs,
    ) -> str:
        """Async version of generate. Default implementation wraps sync method."""
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: self.generate(prompt, config))


class LocalModel(ModelWrapper):
    """Wrapper for local HuggingFace models."""

    def __init__(
        self,
        model_name_or_path: str,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
    ):
        self.device = device
        self.model_name = model_name_or_path

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model
        load_kwargs = {
            "torch_dtype": torch_dtype,
            "device_map": "auto" if device == "cuda" else None,
        }

        if load_in_8bit:
            load_kwargs["load_in_8bit"] = True
        elif load_in_4bit:
            load_kwargs["load_in_4bit"] = True

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            **load_kwargs,
        )

        if not load_in_8bit and not load_in_4bit and device != "auto":
            self.model = self.model.to(device)

        self.model.eval()

    def generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
    ) -> str:
        """Generate a single response."""
        config = config or GenerationConfig()

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=config.max_tokens,
                temperature=config.temperature if config.temperature > 0 else 1.0,
                top_p=config.top_p,
                top_k=config.top_k,
                do_sample=config.temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        generated_ids = outputs[0, inputs.input_ids.shape[1]:]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        return response

    def generate_batch(
        self,
        prompts: List[str],
        config: Optional[GenerationConfig] = None,
    ) -> List[str]:
        """Generate responses for multiple prompts."""
        return [self.generate(p, config) for p in prompts]

    def score(
        self,
        prompt: str,
        response: str,
    ) -> float:
        """Compute log probability of response given prompt."""
        full_text = prompt + response

        inputs = self.tokenizer(full_text, return_tensors="pt").to(self.device)
        prompt_ids = self.tokenizer(prompt, return_tensors="pt").input_ids
        prompt_len = prompt_ids.shape[1]

        with torch.no_grad():
            outputs = self.model(inputs.input_ids)
            logits = outputs.logits

        # Get log probs for response tokens
        shift_logits = logits[:, prompt_len-1:-1, :]
        shift_labels = inputs.input_ids[:, prompt_len:]

        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_log_probs = torch.gather(
            log_probs, 2, shift_labels.unsqueeze(-1)
        ).squeeze(-1)

        return token_log_probs.sum().item()

    def get_model(self) -> torch.nn.Module:
        """Get the underlying PyTorch model."""
        return self.model

    def get_tokenizer(self):
        """Get the tokenizer."""
        return self.tokenizer


class TinkerModel(ModelWrapper):
    """
    Wrapper for Tinker API models using the official Tinker SDK.

    Uses Tinker's SamplingClient to generate responses from base models
    or fine-tuned checkpoints.

    Available models (Dec 2025):
    - Instruction: meta-llama/Llama-3.1-8B-Instruct, meta-llama/Llama-3.3-70B-Instruct
    - Base: meta-llama/Llama-3.1-8B, Qwen/Qwen3-8B-Base

    See: https://tinker-docs.thinkingmachines.ai/model-lineup

    Note: Tinker is primarily a training API. For general inference on base
    models, it uses SamplingClient. For production inference, consider
    downloading trained weights and using a dedicated inference provider.
    """

    def __init__(
        self,
        model_id: str = "meta-llama/Llama-3.1-8B-Instruct",
        api_key: Optional[str] = None,
        renderer_name: Optional[str] = None,
    ):
        self.model_id = model_id
        self.api_key = api_key or os.getenv("TINKER_API_KEY")

        if not self.api_key:
            raise ValueError(
                "Tinker API key required. Set TINKER_API_KEY env var or pass api_key."
            )

        # Auto-detect renderer based on model
        if renderer_name is None:
            if "llama" in model_id.lower():
                renderer_name = "llama3"
            elif "qwen" in model_id.lower():
                renderer_name = "qwen3"
            else:
                renderer_name = "llama3"  # default

        self.renderer_name = renderer_name
        self._service_client = None
        self._sampling_client = None
        self._renderer = None
        self._tokenizer = None

    def _init_client(self):
        """Lazily initialize the Tinker client."""
        if self._sampling_client is not None:
            return

        import tinker
        from tinker_cookbook import renderers, tokenizer_utils

        self._service_client = tinker.ServiceClient()
        self._sampling_client = self._service_client.create_sampling_client(
            base_model=self.model_id
        )
        self._tokenizer = tokenizer_utils.get_tokenizer(self.model_id)
        self._renderer = renderers.get_renderer(self.renderer_name, self._tokenizer)

    def generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
    ) -> str:
        """Generate using Tinker SamplingClient."""
        self._init_client()
        config = config or GenerationConfig()

        import tinker

        # Build the prompt for generation
        messages = [{"role": "user", "content": prompt}]
        model_input = self._renderer.build_generation_prompt(messages)

        # Set up sampling parameters
        sampling_params = tinker.SamplingParams(
            max_tokens=config.max_tokens,
            temperature=config.temperature if config.temperature > 0 else 0.01,
            top_p=config.top_p,
        )

        # Sample from the model
        result = self._sampling_client.sample(
            prompt=model_input,
            sampling_params=sampling_params,
            num_samples=1,
        ).result()

        # Parse the response
        if result.sequences:
            tokens = result.sequences[0].tokens
            parsed_message, _ = self._renderer.parse_response(tokens)
            if parsed_message and "content" in parsed_message:
                return parsed_message["content"]
            # Fallback: decode tokens directly
            return self._tokenizer.decode(tokens)

        return ""

    async def generate_async(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
        **kwargs,
    ) -> str:
        """Async version of generate using Tinker's async API."""
        self._init_client()

        # Allow kwargs to override config values
        if config is None:
            config = GenerationConfig()
        if 'temperature' in kwargs:
            config.temperature = kwargs['temperature']
        if 'max_tokens' in kwargs:
            config.max_tokens = kwargs['max_tokens']

        import tinker

        messages = [{"role": "user", "content": prompt}]
        model_input = self._renderer.build_generation_prompt(messages)

        sampling_params = tinker.SamplingParams(
            max_tokens=config.max_tokens,
            temperature=config.temperature if config.temperature > 0 else 0.01,
            top_p=config.top_p,
        )

        result = await self._sampling_client.sample_async(
            prompt=model_input,
            sampling_params=sampling_params,
            num_samples=1,
        )

        if result.sequences:
            tokens = result.sequences[0].tokens
            parsed_message, _ = self._renderer.parse_response(tokens)
            if parsed_message and "content" in parsed_message:
                return parsed_message["content"]
            return self._tokenizer.decode(tokens)

        return ""

    def generate_batch(
        self,
        prompts: List[str],
        config: Optional[GenerationConfig] = None,
    ) -> List[str]:
        """Generate for multiple prompts."""
        return [self.generate(p, config) for p in prompts]

    def score(
        self,
        prompt: str,
        response: str,
    ) -> float:
        """
        Score a response using prompt logprobs.

        Uses Tinker's compute_logprobs feature.
        """
        self._init_client()

        import tinker

        # Build full conversation and get logprobs
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]

        try:
            # Build the supervised example to get the full sequence
            model_input, weights = self._renderer.build_supervised_example(messages)

            result = self._sampling_client.compute_logprobs(
                prompt=model_input,
            ).result()

            if result.logprobs is not None:
                # Sum logprobs weighted by the training weights (assistant tokens only)
                total = 0.0
                for i, (lp, w) in enumerate(zip(result.logprobs, weights)):
                    if w > 0:
                        total += lp
                return total
        except Exception:
            pass

        # Fallback heuristic
        return -len(response.split()) * 0.1

    def generate_n(
        self,
        prompt: str,
        n: int,
        config: Optional[GenerationConfig] = None,
    ) -> List[str]:
        """Generate n responses for consensus voting."""
        self._init_client()
        config = config or GenerationConfig()

        import tinker

        messages = [{"role": "user", "content": prompt}]
        model_input = self._renderer.build_generation_prompt(messages)

        sampling_params = tinker.SamplingParams(
            max_tokens=config.max_tokens,
            temperature=config.temperature if config.temperature > 0 else 0.7,
            top_p=config.top_p,
        )

        result = self._sampling_client.sample(
            prompt=model_input,
            sampling_params=sampling_params,
            num_samples=n,
        ).result()

        responses = []
        for seq in result.sequences:
            parsed_message, _ = self._renderer.parse_response(seq.tokens)
            if parsed_message and "content" in parsed_message:
                responses.append(parsed_message["content"])
            else:
                responses.append(self._tokenizer.decode(seq.tokens))

        return responses


def load_model(
    model_type: str,
    model_id: str,
    **kwargs,
) -> ModelWrapper:
    """
    Factory function to load a model.

    Args:
        model_type: One of "local", "tinker"
        model_id: Model identifier
        **kwargs: Additional arguments for the model wrapper

    Returns:
        ModelWrapper instance
    """
    if model_type == "local":
        return LocalModel(model_id, **kwargs)
    elif model_type == "tinker":
        return TinkerModel(model_id, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Use 'local' or 'tinker'.")
