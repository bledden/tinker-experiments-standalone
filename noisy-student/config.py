"""
Configuration for Noisy Student experiments.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum


class NoiseType(str, Enum):
    """Types of noise to apply during training."""
    DROPOUT = "dropout"
    INPUT_DROPOUT = "input_dropout"  # Drop tokens from input
    LABEL_SMOOTHING = "label_smoothing"
    GAUSSIAN = "gaussian"  # Add Gaussian noise to embeddings
    PARAPHRASE = "paraphrase"  # Paraphrase inputs
    BACKTRANSLATION = "backtranslation"  # Translate and back-translate


class TaskType(str, Enum):
    """Supported task types."""
    CODE_GENERATION = "code_generation"
    MATH_REASONING = "math_reasoning"
    TEXT_CLASSIFICATION = "text_classification"
    QUESTION_ANSWERING = "question_answering"
    SUMMARIZATION = "summarization"


class PseudoLabelMethod(str, Enum):
    """Method for generating pseudo-labels.

    Three approaches with different tradeoffs:

    CONSENSUS_VOTING (Current Default):
        - All models generate in parallel
        - Jaccard similarity clusters similar outputs
        - Selects label from largest cluster
        - Pro: Fast (parallel), simple
        - Con: Similar models = low diversity, -5.67% vs sequential (Corch experiments)

    LLM_AS_JUDGE (New):
        - Generator (larger model) produces solution
        - Reviewer (smaller model) evaluates pass/fail
        - Generator refines if failed (max N cycles)
        - Pro: Catches bugs/edge cases, higher quality
        - Con: 2-3x API calls, sequential latency

    SEQUENTIAL_COUNCIL (Karpathy-inspired):
        - All models generate solutions (parallel)
        - All models rank each other's solutions (parallel, anonymized)
        - Aggregate rankings to select best
        - Pro: True multi-perspective consensus
        - Con: O(N²) API calls, most expensive
    """
    CONSENSUS_VOTING = "consensus_voting"
    LLM_AS_JUDGE = "llm_as_judge"
    SEQUENTIAL_COUNCIL = "sequential_council"


@dataclass
class TeacherConfig:
    """Configuration for teacher models.

    Models verified working with Tinker SDK + tinker-cookbook:
    - meta-llama/Llama-3.1-8B-Instruct (fast, reliable)
    - meta-llama/Llama-3.3-70B-Instruct (high quality)

    Note: Some models (Kimi, Qwen3-235B) require custom tokenizers
    not yet in tinker-cookbook. Use Llama models for now.
    """
    model_ids: List[str] = field(default_factory=lambda: [
        "meta-llama/Llama-3.1-8B-Instruct",    # Fast, verified working
        "meta-llama/Llama-3.3-70B-Instruct",   # High quality teacher
    ])
    temperature: float = 0.7
    num_samples_per_teacher: int = 2  # Samples per teacher for consensus
    consensus_threshold: float = 0.25  # Low threshold for diverse teacher outputs
    use_tinker_api: bool = True
    tinker_api_url: str = "https://api.tinker.computer/v1"

    # Pseudo-label generation method (user's choice)
    pseudo_label_method: PseudoLabelMethod = PseudoLabelMethod.CONSENSUS_VOTING

    # LLM-as-Judge settings
    max_refinement_cycles: int = 2  # Max fix attempts before rejection

    # Sequential Council settings (Karpathy-style)
    anonymize_for_ranking: bool = True  # Prevents model favoritism


@dataclass
class NoiseConfig:
    """Configuration for noise injection."""
    noise_types: List[NoiseType] = field(default_factory=lambda: [
        NoiseType.DROPOUT,
        NoiseType.INPUT_DROPOUT,
    ])
    dropout_rate: float = 0.1
    input_dropout_rate: float = 0.1  # Probability of dropping each token
    label_smoothing: float = 0.1
    gaussian_std: float = 0.1
    apply_to_embeddings: bool = True


@dataclass
class StudentConfig:
    """Configuration for student model training.

    For local training (HuggingFace - no auth needed):
    - TinyLlama/TinyLlama-1.1B-Chat-v1.0 (open, recommended for testing)
    - microsoft/phi-2 (open)
    - Qwen/Qwen2.5-0.5B (open)

    For Tinker GPU training:
    - meta-llama/Llama-3.1-8B (recommended for production)
    - Qwen/Qwen3-8B-Base
    """
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # Open model, no HF auth
    learning_rate: float = 2e-5
    batch_size: int = 8
    num_epochs: int = 3
    warmup_ratio: float = 0.1
    # Increased weight decay to prevent overfitting on small pseudo-labeled datasets
    weight_decay: float = 0.05
    max_length: int = 512
    gradient_accumulation_steps: int = 4
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    # Increased LoRA dropout for regularization
    lora_dropout: float = 0.1


@dataclass
class IterationConfig:
    """Configuration for iterative training."""
    num_iterations: int = 3
    student_becomes_teacher: bool = True
    increase_data_each_iteration: bool = True
    data_multiplier: float = 1.5  # Increase unlabeled data each iteration
    filter_by_confidence: bool = True
    # Lower confidence threshold - 0.8 was too aggressive, filtering out most pseudo-labels
    # 0.5 allows more samples through while still filtering low-quality ones
    min_confidence: float = 0.5


@dataclass
class ExperimentConfig:
    """Full experiment configuration."""
    experiment_name: str = "noisy_student_llm"
    task_type: TaskType = TaskType.CODE_GENERATION

    # Data configuration
    labeled_data_path: Optional[str] = None
    unlabeled_data_path: Optional[str] = None
    test_data_path: Optional[str] = None
    num_unlabeled_samples: int = 10000

    # Sub-configurations
    teacher: TeacherConfig = field(default_factory=TeacherConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    student: StudentConfig = field(default_factory=StudentConfig)
    iteration: IterationConfig = field(default_factory=IterationConfig)

    # Output
    output_dir: str = "./outputs"
    save_checkpoints: bool = True
    log_to_wandb: bool = False
    wandb_project: str = "noisy-student-llm"

    # GPU configuration (Tinker infrastructure)
    use_gpu_cluster: bool = False
    gpu_type: str = "gpu-a100-80gb"  # See TinkerGPUConfig for options

    # Random seed
    seed: int = 42


# Preset configurations for different tasks
PRESETS: Dict[str, ExperimentConfig] = {
    "code_generation_small": ExperimentConfig(
        experiment_name="code_gen_small",
        task_type=TaskType.CODE_GENERATION,
        num_unlabeled_samples=1000,
        student=StudentConfig(
            model_name="meta-llama/Llama-3.1-8B",  # Tinker base model
            num_epochs=2,
        ),
        iteration=IterationConfig(num_iterations=2),
    ),
    "math_reasoning": ExperimentConfig(
        experiment_name="math_reasoning",
        task_type=TaskType.MATH_REASONING,
        num_unlabeled_samples=5000,
        student=StudentConfig(
            model_name="meta-llama/Llama-3.1-8B",  # Tinker base model
        ),
        teacher=TeacherConfig(
            num_samples_per_teacher=5,  # More samples for math
            consensus_threshold=0.8,  # Higher threshold for math
        ),
    ),
}


def get_config(preset: Optional[str] = None, **overrides) -> ExperimentConfig:
    """Get configuration, optionally from preset with overrides."""
    if preset and preset in PRESETS:
        config = PRESETS[preset]
    else:
        config = ExperimentConfig()

    # Apply overrides
    for key, value in overrides.items():
        if hasattr(config, key):
            setattr(config, key, value)

    return config
