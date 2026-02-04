# Token-Level Noise Augmentation in LLM Distillation: A Negative Result

**Date:** December 19, 2025
**Authors:** Facilitair Research
**Status:** Completed Experiment

---

## Abstract

We investigate whether noise augmentation strategies from computer vision—specifically dropout and token-level input perturbation—transfer to large language model distillation. Using a controlled experiment with 10 random seeds, we find that token-level noise **significantly harms** training performance (p=0.0018, Hedges' g=1.57). This negative result suggests that naive adaptation of image-domain augmentation to language requires careful reconsideration of semantic preservation.

---

## 1. Introduction

### 1.1 Background

Noisy Student Training (Xie et al., 2020) demonstrated remarkable improvements in image classification by applying stochastic depth, dropout, and RandAugment during student training on pseudo-labeled data. The core hypothesis: **noise acts as regularization, preventing the student from overfitting to teacher mistakes**.

This approach achieved state-of-the-art results on ImageNet, suggesting a general principle that might transfer to other domains.

### 1.2 Research Question

> **Does token-level noise augmentation improve LLM training on pseudo-labeled data?**

We test whether the noisy student regularization effect transfers from vision to language by applying:
- **Dropout** (10% on model activations)
- **Input dropout** (10% token drop rate)

### 1.3 Hypothesis

Following Xie et al., we hypothesized that noise would improve generalization by preventing memorization of potentially incorrect pseudo-labels.

---

## 2. Methodology

### 2.1 Experimental Setup

| Component | Configuration |
|-----------|---------------|
| **Student Model** | Qwen/Qwen3-4B-Instruct-2507 |
| **Adaptation** | LoRA (rank 32) |
| **Teacher Model** | Qwen/Qwen3-30B-A3B (single model) |
| **Task** | Code generation |
| **Training Data** | 50 pseudo-labeled prompts |
| **Training Steps** | 50 per condition |
| **Random Seeds** | 10 |
| **Infrastructure** | Tinker SDK for distributed training |

### 2.2 Noise Configuration

```python
NoiseConfig(
    noise_types=[NoiseType.DROPOUT, NoiseType.INPUT_DROPOUT],
    dropout_rate=0.10,
    input_dropout_rate=0.10,
)
```

**Input Dropout Implementation:**
```python
def _apply_input_dropout(self, data: Dict, **kwargs) -> Dict:
    """Randomly drops tokens from the input prompt."""
    tokens = prompt.split()
    kept_tokens = []
    for token in tokens:
        if random.random() > self.config.input_dropout_rate:
            kept_tokens.append(token)
    data["prompt"] = " ".join(kept_tokens)
    return data
```

### 2.3 Conditions

1. **With Noise:** Dropout (10%) + Input Dropout (10%)
2. **Without Noise:** Standard training (no augmentation)

### 2.4 Evaluation Metric

- **Primary:** Final training loss after 50 steps
- **Secondary:** Average loss across all steps

---

## 3. Results

### 3.1 Summary Statistics

| Condition | Mean Loss | Std Dev | 95% CI |
|-----------|-----------|---------|--------|
| **With Noise** | 4.097 | 0.339 | [3.85, 4.34] |
| **Without Noise** | 3.657 | 0.173 | [3.53, 3.78] |

### 3.2 Individual Seed Results

#### With Noise
| Seed | Final Loss |
|------|------------|
| 0 | 4.395 |
| 1 | 3.984 |
| 2 | 4.564 |
| 3 | 3.714 |
| 4 | 4.175 |
| 5 | 4.017 |
| 6 | 3.844 |
| 7 | 3.742 |
| 8 | 4.660 |
| 9 | 3.877 |

#### Without Noise
| Seed | Final Loss |
|------|------------|
| 0 | 3.663 |
| 1 | 3.659 |
| 2 | 3.529 |
| 3 | 4.088 |
| 4 | 3.588 |
| 5 | 3.793 |
| 6 | 3.607 |
| 7 | 3.500 |
| 8 | 3.601 |
| 9 | 3.539 |

### 3.3 Statistical Analysis

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **t-statistic** | 3.660 | — |
| **p-value** | 0.0018 | Highly significant |
| **Effect Size (Hedges' g)** | 1.568 | Large |
| **Alpha** | 0.05 | — |

**Conclusion:** Training without noise produces significantly lower loss (p < 0.01) with a large effect size.

### 3.4 Variance Analysis

The noise condition exhibits **2× higher variance** (std=0.339 vs 0.173), indicating that token dropout introduces training instability.

---

## 4. Discussion

### 4.1 Why Noise Hurts in Language (vs. Vision)

The negative result can be explained by fundamental differences between image and language augmentation:

| Aspect | Image Augmentation | Token Dropout |
|--------|-------------------|---------------|
| **Semantic Preservation** | Flips, crops, color jitter preserve meaning | Dropping tokens destroys meaning |
| **Example** | Flipped cat is still a cat | "Write function calculate" ≠ "Write a function to calculate Fibonacci" |
| **Information Density** | Pixels are redundant | Tokens carry dense information |

### 4.2 The Short Training Problem

At 50 steps, models are in early learning—not yet at risk of overfitting. Regularization benefits typically emerge after hundreds of steps when the model begins memorizing training data.

```
Training Phase:      [Early Learning] → [Fitting] → [Overfitting]
Steps:                    1-100          100-500      500+
Regularization Helps:       ✗              ~            ✓
```

### 4.3 Pseudo-Label Quality

All pseudo-labels were used regardless of confidence:
```
Training on 50/50 pseudo-labels (conf >= 0.0)
```

The original noisy student paper emphasizes filtering by confidence. Training on low-confidence (potentially wrong) labels + destructive noise compounds the problem.

### 4.4 Single Teacher Limitation

We used a single 30B teacher rather than an ensemble. The original paper's success relied on diverse teachers whose consensus labels are more robust. Our pseudo-labels may contain systematic biases that noise cannot correct.

---

## 5. Related Work

### 5.1 Original Noisy Student (Xie et al., 2020)
- **Domain:** ImageNet classification
- **Noise:** RandAugment, dropout, stochastic depth
- **Result:** +3.4% accuracy improvement
- **Key Insight:** Noise prevents overfitting to teacher errors

### 5.2 TTRL (Test-Time Reinforcement Learning)
- **Domain:** Mathematical reasoning
- **Approach:** Majority voting as reward signal
- **Result:** +211% on AIME 2024
- **Key Insight:** Consensus reduces label noise naturally

### 5.3 Self-Training Collapse (2025)
- **Finding:** Self-training initially helps but leads to reward hacking
- **Key Insight:** Feedback design is critical for sustainable improvement

---

## 6. Implications

### 6.1 What This Experiment Does NOT Prove

This experiment does **not** prove that noisy student training fails for LLMs. It proves that:

> **Token-level input dropout hurts short-run supervised distillation on low-confidence pseudo-labels from a single teacher.**

### 6.2 Recommendations for Future Work

1. **Use RL with verifiable rewards** (code execution, math checking) instead of supervised distillation
2. **Apply embedding-level noise** instead of token dropout (semantic-preserving)
3. **Filter pseudo-labels by confidence** (>0.8) or use majority voting
4. **Train longer** (200-500+ steps) to observe regularization benefits
5. **Use teacher ensembles** for diverse, robust pseudo-labels

---

## 7. Conclusion

We find that naive adaptation of image-domain noise augmentation to LLM training produces significant negative effects. Token-level dropout destroys semantic content that is critical for language understanding.

The proper adaptation of noisy student to LLMs likely requires:
1. Semantic-preserving noise (sampling variance, not token dropping)
2. Reinforcement learning with verifiable rewards
3. Consensus-based pseudo-labeling

This negative result motivates our subsequent experiment design using RLVR (Reinforcement Learning with Verifiable Rewards) and majority voting, as proposed by the Thinking Machines Lab.

---

## 8. Reproducibility

### 8.1 Data Availability

Results and configuration: `outputs/tinker_noisy_student_10seeds_wandb/`

### 8.2 Experiment Tracking

WandB Project: [facilitair/noisy-student](https://wandb.ai/facilitair/noisy-student)

### 8.3 Code

```bash
cd noisy-student
python tinker_student_trainer.py --n-seeds 10 --wandb
```

---

## Appendix A: Raw Data

```json
{
  "experiment": "noisy_student_tinker",
  "timestamp": "2025-12-19T18:56:02.580664",
  "n_seeds": 10,
  "max_steps": 50,
  "conditions": {
    "with_noise": {
      "final_losses": [4.395, 3.984, 4.564, 3.714, 4.175, 4.017, 3.844, 3.742, 4.660, 3.877],
      "statistics": {"mean": 4.097, "std": 0.339, "ci_lower": 3.855, "ci_upper": 4.340}
    },
    "without_noise": {
      "final_losses": [3.663, 3.659, 3.529, 4.088, 3.588, 3.793, 3.607, 3.500, 3.601, 3.539],
      "statistics": {"mean": 3.657, "std": 0.173, "ci_lower": 3.533, "ci_upper": 3.781}
    }
  },
  "comparison": {
    "t_statistic": 3.660,
    "p_value": 0.0018,
    "effect_size": 1.568,
    "interpretation": "large"
  }
}
```

---

## References

1. Xie, Q., Luong, M. T., Hovy, E., & Le, Q. V. (2020). Self-training with noisy student improves imagenet classification. CVPR 2020.

2. RLVR: Reinforcement Learning with Verifiable Rewards (arXiv:2506.14245)

3. Can Large Reasoning Models Self-Train? (arXiv:2505.21444)

4. TTRL: Test-Time Reinforcement Learning (arXiv:2504.16084)

5. Thinking Machines Lab. Noisy Student for LLMs Project Proposal. https://github.com/thinking-machines-lab/tinker-project-ideas
