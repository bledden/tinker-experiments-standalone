# Project 3: Noisy Student for LLMs

## Research Question

Can "noisy student" style self-training improve LLM performance on specific tasks without labeled data?

## Background

Noisy Student Training (Xie et al., 2020) achieved state-of-the-art on ImageNet by:
1. Training a teacher model on labeled data
2. Using teacher to pseudo-label unlabeled data
3. Training a student model on pseudo-labels WITH noise (dropout, data augmentation)
4. Student becomes new teacher, iterate

The key insight: **noise during student training acts as regularization**, preventing overfitting to teacher mistakes.

## V2 Implementation: RLVR with Iterative Self-Training

Based on the Thinking Machines Lab proposal, V2 uses:
- **Reinforcement Learning with Verifiable Rewards (RLVR)** - code execution / math verification
- **Consensus-based pseudo-labeling** - no explicit noise injection needed
- **Iterative self-training cycles**

See [EXPERIMENT_V2_DESIGN.md](EXPERIMENT_V2_DESIGN.md) for full specification.

### Quick Start

```bash
# Run with defaults (code generation, 3 iterations)
python run_noisy_student_v2.py

# Run with multiple seeds for statistical rigor
python run_noisy_student_v2.py --n-seeds 10

# Quick test run (1 iteration, 50 steps)
python run_noisy_student_v2.py --quick

# Custom settings
python run_noisy_student_v2.py --model Qwen/Qwen3-4B-Instruct-2507 --lora-rank 32 --n-iterations 3
```

### Key Parameters (Post-Overfitting Fixes)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--lr` | 5e-6 | Learning rate (lowered from 1e-5 to prevent overfitting) |
| `--confidence` | 0.125 | Confidence threshold (lowered from 0.5 for more pseudo-labels) |
| `--n-iterations` | 3 | Self-training iterations |
| `--steps` | 200 | Training steps per iteration |
| `--n-consensus` | 8 | Samples for consensus labeling |

### Overfitting Prevention

Initial experiments showed severe overfitting (training 87-100%, eval 9-14%). Fixes applied:
1. **Lower learning rate (5e-6)** - RL gradients are noisy
2. **Lower confidence threshold (0.125)** - 0.5 was filtering out most pseudo-labels
3. **Weight decay (0.01)** - L2 regularization
4. **Early stopping** - patience=5 evaluation cycles
5. **More frequent eval (every 25 steps)** - catch overfitting early

### Checkpointing and Resume

The experiment supports automatic checkpointing to handle interruptions.

```bash
# If interrupted, simply re-run the same command
python run_noisy_student_v2.py

# The experiment will:
# 1. Load checkpoint from outputs/noisy_student_v2/checkpoint.json
# 2. Skip completed iterations
# 3. Restore pseudo-labeled data
# 4. Continue from where it left off
```

**To restart from scratch:**
```bash
rm outputs/noisy_student_v2/checkpoint.json
python run_noisy_student_v2.py
```

## Hypothesis

For LLMs, we hypothesize:
1. Multiple diverse models provide better pseudo-labels than a single model (ensemble reduces variance)
2. Adding noise during fine-tuning (dropout, input perturbation) improves generalization
3. Self-consistency filtering can identify high-quality pseudo-labels
4. Iterative training leads to progressive improvement

## Experimental Design

### Phase 1: Baseline
- Select target task (e.g., code generation, math reasoning)
- Establish baseline performance of student model

### Phase 2: Teacher Ensemble
- Use 3-5 different teacher models (e.g., GPT-4, Claude, Gemini via Tinker API)
- Generate pseudo-labels with confidence scores
- Measure agreement and select high-consensus examples

### Phase 3: Noisy Student Training
- Fine-tune student on pseudo-labels
- Apply noise: dropout, input word dropout, label smoothing
- Compare to training without noise

### Phase 4: Iteration
- Student becomes teacher
- Repeat process
- Measure improvement over iterations

## Key Metrics

1. **Task Performance**: Accuracy, F1, etc. on held-out test set
2. **Calibration**: Are model confidences well-calibrated?
3. **Generalization**: Performance on out-of-distribution examples
4. **Efficiency**: Training samples needed for X% improvement

## Implementation

```
noisy-student/
├── README.md
├── EXPERIMENT_V2_DESIGN.md    # Full V2 experiment specification
├── config.py                  # Experiment configuration
├── run_noisy_student_v2.py    # V2 main entry point (RLVR)
├── iterative_self_trainer.py  # Iterative self-training loop
├── tinker_rlvr_trainer.py     # RLVR trainer with Tinker SDK
├── pseudo_label_generator.py  # Pseudo-label base classes
├── teacher_ensemble.py        # Multi-model pseudo-labeling
├── noise_augmentation.py      # Noise injection strategies
├── student_trainer.py         # Noisy student training loop
├── run_experiments.py         # V1 experiment runner
└── outputs/
    └── noisy_student_v2/
        ├── checkpoint.json    # Resume checkpoint (auto-generated)
        └── final_results.json # Experiment results
```

## Connection to Facilitair

This directly maps to Facilitair's capabilities:
- **Teacher Ensemble**: Use MCP service integrations to query multiple models
- **Orchestration**: The foundation model can route to optimal teachers per task
- **Continuous Learning**: Train student → collect feedback → improve

## References

- Xie et al. (2020). "Self-Training With Noisy Student Improves ImageNet Classification"
- He et al. (2020). "Revisiting Self-Training for Neural Sequence Generation"
- Wang et al. (2021). "Self-Training with Weak Supervision"
- TTRL: Test-Time Reinforcement Learning (arXiv:2504.16084)
- RLVR: Reinforcement Learning with Verifiable Rewards (arXiv:2506.14245)
