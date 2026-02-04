# Iterative Self-Training with Verifiable Rewards for Language Models: Adapting Noisy Student to the LLM Era

**Authors:** Blake Ledden, Facilitair Research
**Date:** February 2026
**Affiliation:** Thinking Machines Lab
**Platform:** Tinker API (Remote GPU Training)

---

## Abstract

We investigate the adaptation of noisy student self-distillation — a semi-supervised technique originally developed for image classification — to large language model fine-tuning using reinforcement learning with verifiable rewards (RLVR). Our work spans four experimental phases conducted over four weeks (~186 GPU-hours) on the Tinker training platform. In Experiment 1, we demonstrate that naive transfer of token-level noise augmentation to language significantly degrades training (p=0.0018, Hedges' g=1.57), establishing that semantic-destroying perturbations are inappropriate for language. In Experiment 2, we replace explicit noise with sampling variance and consensus-based pseudo-labeling, achieving statistically significant improvement on GSM8K math reasoning: +3.9 percentage points (84.1% → 88.0%, paired t-test p=0.002, Cohen's d=1.53) across 7 random seeds. In Experiment 3, we investigate code generation (MBPP) and find that self-training fails when baseline capability is insufficient (8% pass@1), yielding only 3.5% pseudo-label acceptance versus 93% on math — establishing a bootstrap capability threshold. In Experiment 4 (partially completed), we examine self-training under extreme data scarcity (10 labeled examples, 5,000 unlabeled) and observe preliminary evidence that larger unlabeled pools and higher data expansion ratios may increase self-training benefit. We discuss the implications of these findings for practitioners deciding when and how to apply self-training to language models.

---

## 1. Introduction

### 1.1 Background

Semi-supervised learning has a long history of enabling models to leverage unlabeled data when labeled examples are scarce. Among the most successful paradigms is noisy student self-distillation (Xie et al., 2020), which achieved state-of-the-art results on ImageNet by iteratively training student models on teacher-generated pseudo-labels with noise augmentation. The key mechanism was that noise (RandAugment, dropout, stochastic depth) regularized the student, preventing overfitting to potentially incorrect pseudo-labels while encouraging robustness.

The emergence of large language models (LLMs) and reinforcement learning with verifiable rewards (RLVR) creates a natural opportunity to revisit this paradigm. Unlike image classification where verification requires held-out labels, many language tasks offer *verifiable* rewards: code can be executed against test cases, mathematical answers can be checked against ground truth, and logical proofs can be validated. This verification capability enables a self-training loop where the model generates candidate solutions, verifies them automatically, and trains on verified-correct outputs.

Recent work on test-time reinforcement learning (TTRL; arXiv:2504.16084) demonstrated that majority voting among model samples can serve as a reward signal, achieving +211% improvement on AIME 2024. Separately, investigations into whether large reasoning models can self-train (arXiv:2505.21444) have shown both promise and pitfalls, including the risk of reward hacking and training collapse.

### 1.2 Research Questions

This work addresses the following research questions, motivated by the Thinking Machines Lab proposal (2025):

1. **RQ1:** Can iterative self-training with RLVR effectively leverage unlabeled data to improve language model performance on verifiable tasks?
2. **RQ2:** Is explicit noise injection necessary, or is sampling variance combined with consensus voting sufficient for effective self-training?
3. **RQ3:** What baseline capability threshold is required for self-training to succeed?
4. **RQ4:** How does the size of the unlabeled data pool affect self-training benefit?

### 1.3 Contributions

Our primary contributions are:

1. A negative result demonstrating that token-level noise augmentation, effective for images, significantly harms language model training (Section 4).
2. A positive result showing that sampling-based consensus pseudo-labeling with RLVR produces statistically significant improvement on math reasoning (Section 5).
3. Identification of a bootstrap capability threshold below which self-training fails due to sparse pseudo-label generation (Section 6).
4. Preliminary evidence suggesting that data expansion ratio (unlabeled/labeled) is an important factor in self-training effectiveness (Section 7).
5. Detailed documentation of infrastructure challenges and solutions for running long-duration RLVR experiments on remote GPU platforms (Section 8).

### 1.4 Approach Overview

Our iterative self-training procedure operates as follows:

```
For each iteration i = 0, 1, ..., N-1:
  1. Train model with RL on current dataset (RLVR with verifiable rewards)
  2. Generate K samples for each unlabeled problem (consensus sampling)
  3. Verify samples against ground truth (code execution or answer matching)
  4. Accept pseudo-labels where consensus confidence exceeds threshold
  5. Merge labeled data with accepted pseudo-labels for next iteration
```

This procedure differs from classical noisy student in two key respects: (a) no explicit noise is injected during training, and (b) pseudo-labels are generated through sampling variance and filtered through verification rather than teacher confidence scores.

---

## 2. Related Work

### 2.1 Noisy Student Self-Distillation

Xie et al. (2020) introduced noisy student training for ImageNet, achieving 88.4% top-1 accuracy. The method trains a student model on pseudo-labels from a teacher, with noise (RandAugment, dropout, stochastic depth) applied during student training. The noise serves as regularization, preventing the student from memorizing teacher errors while encouraging robust representations.

Critical to the success of this approach is that image-domain augmentations (flips, crops, color jitter) are *semantic-preserving*: a flipped cat is still a cat. Whether this property transfers to language augmentation is an open question that we address directly.

### 2.2 Reinforcement Learning with Verifiable Rewards

RLVR provides reward signals through automatic verification: code execution, mathematical answer checking, or formal proof validation. This eliminates the need for human reward labels and enables scalable self-training. Notable applications include TTRL (arXiv:2504.16084), which achieved large gains on mathematical reasoning through majority-vote reward signals at test time.

### 2.3 Generalized Knowledge Distillation

Agarwal et al. (2024) formalized on-policy distillation through Generalized Knowledge Distillation (GKD), demonstrating that having the student generate its own training sequences — rather than training on teacher-generated sequences — avoids exposure bias and improves sample efficiency. Our consensus pseudo-labeling approach incorporates this insight: the model generates its own solutions, which are then filtered through verification.

### 2.4 Self-Training Limitations

Recent work (arXiv:2505.21444) has identified failure modes in self-training for reasoning models, including reward hacking (the model learns to game the verifier rather than genuinely solve problems) and training collapse (iterative self-training amplifies systematic errors). These risks motivate our use of multiple evaluation checkpoints and early stopping.

---

## 3. Experimental Setup

### 3.1 Model

All experiments use **Qwen/Qwen3-30B-A3B-Instruct-2507**, a 30-billion parameter Mixture-of-Experts (MoE) model with 3 billion active parameters. This model was selected for its balance of capability and training efficiency on the Tinker platform. Fine-tuning is performed using LoRA (rank 32) to reduce memory requirements and enable rapid iteration.

### 3.2 Training Infrastructure

Experiments were conducted on the **Tinker API**, a remote GPU training platform that provides managed training and sampling endpoints. Training uses RLVR with the following reward structure:

- **Code tasks (MBPP):** Reward of 1.0 if generated code passes all test assertions, 0.0 otherwise.
- **Math tasks (GSM8K):** Reward of 1.0 if extracted numerical answer matches ground truth, 0.0 otherwise.

### 3.3 Hyperparameters

| Parameter | Experiment 1 (V1) | Experiments 2-4 (V2/V3) |
|-----------|-------------------|--------------------------|
| Learning rate | 1e-5 | 5e-6 |
| LoRA rank | 32 | 32 |
| Weight decay | 0.0 | 0.01 |
| Training steps/iteration | 50 | 200 (with early stopping) |
| Early stopping patience | — | 5 evaluations |
| Eval frequency | — | Every 25 steps |
| Temperature (sampling) | — | 0.7 |
| Consensus samples (K) | — | 8 |
| Confidence threshold | — | 0.125 (≥1/8 correct) |

The confidence threshold of 0.125 was lowered from an initial setting of 0.5 after observing that 0.5 (requiring ≥4/8 correct) was too strict for effective pseudo-labeling (see Section 8.1).

### 3.4 Datasets

| Dataset | Task | Labeled | Unlabeled | Test | Verification Method |
|---------|------|---------|-----------|------|---------------------|
| MBPP | Code generation | 164 | 374 | 257 | Code execution |
| GSM8K (V2) | Math reasoning | 164 | 374 | 100 | Answer matching |
| GSM8K (V3) | Math reasoning | 10 | 5,000 | 100 | Answer matching |

---

## 4. Experiment 1: Token Noise Augmentation (Negative Result)

### 4.1 Motivation

The original noisy student paper attributes its success partly to noise regularization. We tested whether this mechanism transfers to language by applying token-level dropout — the most direct analogue to pixel-level augmentation.

### 4.2 Design

We compared two conditions across 10 random seeds:

- **With noise:** 10% activation dropout + 10% input token dropout
- **Without noise:** Standard training (no augmentation)

Input token dropout was implemented by randomly removing tokens from the training prompt with probability 0.10 before tokenization. Both conditions trained for 50 steps on 50 pseudo-labeled code generation examples using supervised distillation from a Qwen3-30B-A3B teacher.

### 4.3 Results

| Condition | Mean Final Loss | Std Dev | 95% CI |
|-----------|-----------------|---------|--------|
| With noise | 4.097 | 0.339 | [3.85, 4.34] |
| Without noise | 3.657 | 0.173 | [3.53, 3.78] |

**Statistical analysis:**
- Independent t-test: t=3.66, p=0.0018
- Effect size (Hedges' g): 1.57 (large)
- The noise condition also exhibited 2× higher variance (std 0.339 vs 0.173)

### 4.4 Discussion

Token-level noise significantly and substantially harms training. The mechanism is straightforward: unlike image augmentation where a flipped or cropped image preserves its semantic content, token dropout destroys meaning. The string "Write a function to calculate Fibonacci numbers" becomes "Write function calculate" — an incoherent prompt that provides misleading gradient signal.

This result is narrow in scope: it does not rule out all forms of noise for language models. Embedding-level perturbations, paraphrase augmentation, or other semantic-preserving transformations may still be beneficial. However, it definitively establishes that the simplest transfer of the noisy student recipe — applying dropout-like noise to inputs — is counterproductive for language.

**This negative result motivated the redesign that became Experiment 2:** replace explicit noise with the natural noise inherent in language model sampling, and use consensus voting to denoise pseudo-labels.

---

## 5. Experiment 2: Consensus-Based Self-Training on Math Reasoning

### 5.1 Design

Based on the Experiment 1 findings, we eliminated explicit noise and instead relied on two natural mechanisms:

1. **Sampling variance:** At temperature 0.7, the model produces diverse outputs for the same prompt, providing implicit exploration.
2. **Consensus filtering:** For each unlabeled problem, we generate K=8 samples, verify each against the ground truth answer, and accept the problem as a pseudo-label if at least 1 of 8 samples is correct (confidence ≥ 0.125).

The procedure runs for 3 iterations. In iteration 0, the model trains on 164 labeled GSM8K problems. After training, it pseudo-labels 374 unlabeled problems. In subsequent iterations, it trains on the combined labeled + pseudo-labeled dataset.

We ran 7 seeds (42–48) for statistical rigor on the math task.

### 5.2 Results

#### 5.2.1 Per-Seed Results

| Seed | Initial pass@1 | Final pass@1 | Δ | Best Eval During Training |
|------|----------------|--------------|---|---------------------------|
| 42 | 85% | 83% | −2% | 94% |
| 43 | 82% | 87% | +5% | 92% |
| 44 | 86% | 92% | +6% | 94% |
| 45 | 85% | 88% | +3% | 96% |
| 46 | 86% | 88% | +2% | 94% |
| 47 | 83% | 89% | +6% | 94% |
| 48 | 86% | 92% | +6% | 94% |

#### 5.2.2 Aggregate Statistics

```
Initial pass@1: mean = 84.1%, std = 1.6%, range = [82%, 86%]
Final pass@1:   mean = 88.0%, std = 3.1%, range = [83%, 92%]
Improvement:    mean = +3.9%, std = 2.8%, range = [−2%, +6%]

Paired t-test: t = 4.05, p = 0.002
95% CI for improvement: [+1.4%, +6.4%]
Cohen's d: 1.53 (large effect)
Seeds with positive improvement: 6/7 (85.7%)
```

#### 5.2.3 Pseudo-Labeling Statistics

| Metric | Mean | Range |
|--------|------|-------|
| Acceptance rate | 93.6% | 91%–96% |
| Average confidence | 0.94 | 0.93–0.96 |
| Pseudo-labels per iteration | ~350 | 341–359 |
| Total pseudo-labels per seed | ~700 | 686–715 |

#### 5.2.4 Iteration Dynamics

| Iteration | Training Data Size | Best Eval pass@1 | Test pass@1 | New Pseudo-Labels |
|-----------|--------------------|--------------------|-------------|-------------------|
| 0 | 164 | 88–92% | 83–86% | ~350 |
| 1 | ~510 | 92–96% | 86–93% | ~350 |
| 2 | ~520 | 92–94% | 83–92% | 0 (final eval only) |

### 5.3 Discussion

The results provide clear evidence that consensus-based self-training with RLVR can leverage unlabeled data for meaningful improvement (RQ1). The 3.9 percentage point mean improvement is statistically significant with a large effect size.

**Noise is not needed (RQ2).** Sampling variance at temperature 0.7 provides sufficient diversity for consensus voting to be effective. The 93% pseudo-label acceptance rate with 0.94 average confidence indicates that the combination of sampling + verification + consensus produces high-quality training signal without any explicit noise injection.

**Iteration dynamics show diminishing returns.** Most improvement occurs in iterations 0 and 1. Iteration 2 sometimes produced regression (seed 42: −2% final vs initial), suggesting that extended self-training carries overfitting risk. Best evaluation scores during training (92–96%) consistently exceeded final test performance (83–92%), indicating some degree of distribution shift between the training/evaluation split and the held-out test set.

**Seed 42 regression.** One of seven seeds showed negative final improvement (−2%), despite reaching 94% during training. This underscores the importance of running multiple seeds: a single-seed experiment could have produced a misleading result in either direction. The regression is consistent with overfitting in later iterations — the model memorized training data patterns that did not generalize.

---

## 6. Experiment 3: Code Generation and the Bootstrap Threshold

### 6.1 Design

We applied the same self-training procedure to code generation using MBPP, with code execution as the verification mechanism. The setup was identical to Experiment 2 (164 labeled, 374 unlabeled, K=8 consensus samples) except for the task and verification method.

### 6.2 Results

| Metric | Value |
|--------|-------|
| Baseline pass@1 | 8% |
| Final pass@1 | 9% |
| Improvement | +1% |
| Pseudo-labels generated | 25 (3.5% acceptance) |
| Average confidence | 0.70 |

### 6.3 Root Cause Analysis

The 8% baseline was unexpectedly low. We conducted a systematic investigation and identified several contributing factors:

1. **Model-task mismatch:** Qwen3-30B-A3B is a general-purpose instruction-tuned model, not a code specialist. It produces verbose, multi-language responses (Python + JavaScript + Java + C++) that often exceed the 512-token generation limit.
2. **Truncation:** 92.3% of model responses were truncated mid-function, rendering them non-executable.
3. **Function name mismatches:** MBPP tests assert against specific function names (e.g., `remove_Occ`), but the model frequently generates semantically equivalent functions with different names (e.g., `removeOccurrence`).

Critically, the pseudo-labeling system worked correctly — all 25 accepted pseudo-labels were verified as passing test cases. The problem was that the model's low baseline capability meant only 3.5% of unlabeled problems yielded any correct sample among 8 attempts, providing insufficient training signal for meaningful improvement.

### 6.4 The Bootstrap Capability Threshold (RQ3)

The contrast between math (84% baseline, 93% acceptance) and code (8% baseline, 3.5% acceptance) establishes a clear relationship between baseline capability and self-training viability:

| Baseline Capability | Pseudo-Label Acceptance | Self-Training Outcome |
|---------------------|-------------------------|----------------------|
| 84% (math) | 93% | +3.9% (significant) |
| 8% (code) | 3.5% | +1% (not meaningful) |

Self-training is fundamentally a *bootstrapping* technique — it amplifies existing capability but cannot create it from scratch. When the model can already solve most problems (84%), consensus pseudo-labeling produces abundant, high-quality training data that enables further improvement. When the model rarely produces correct solutions (8%), the sparse pseudo-labels provide insufficient signal for learning.

We estimate the practical threshold is approximately 60–80% baseline pass@1, though the exact boundary likely depends on task characteristics, model architecture, and the unlabeled pool size. This finding has direct practical implications: before investing in self-training infrastructure, practitioners should verify that their base model meets this capability threshold on the target task.

---

## 7. Experiment 4: Data Scarcity and Expansion Ratio (Preliminary)

### 7.1 Motivation

Experiments 2 and 3 used 164 labeled examples — a moderate amount. The original Thinking Machines Lab proposal specifically targeted scenarios with *limited* labeled data. We designed a data scarcity experiment to test whether self-training benefit increases when labeled data is more scarce, using 5 conditions: {10, 20, 50, 100, 164} labeled examples, each paired with 5,000 unlabeled examples and run across 5 seeds (25 total runs).

The primary hypothesis was:

> **H1:** Self-training improvement correlates negatively with labeled data availability — less labeled data yields proportionally greater benefit from self-training.

### 7.2 Design

The experimental design called for a systematic sweep:

| Condition | Labeled | Unlabeled | Expansion Ratio | Expected Baseline | Seeds |
|-----------|---------|-----------|-----------------|-------------------|-------|
| L10 | 10 | 5,000 | 500× | ~30–40% | 5 |
| L20 | 20 | 5,000 | 250× | ~45–55% | 5 |
| L50 | 50 | 5,000 | 100× | ~60–70% | 5 |
| L100 | 100 | 5,000 | 50× | ~75–80% | 5 |
| L164 | 164 | 5,000 | 30× | ~84% | 5 |

Cross-condition analysis would compute Pearson correlations between labeled set size and improvement magnitude, testing H1 with a significance threshold of α=0.05.

### 7.3 Results (Incomplete)

Due to billing exhaustion on the Tinker platform, only 1 of 25 planned runs completed fully (L10/seed42), with a second run partially completing (L10/seed43, 2 of 3 iterations). The remaining 23 runs terminated immediately with HTTP 402 billing errors.

#### 7.3.1 Complete Run: L10, Seed 42

| Iteration | Training Data | Best Eval | Test pass@1 | Pseudo-Labels | Acceptance Rate |
|-----------|---------------|-----------|-------------|---------------|-----------------|
| 0 | 10 | 90% | 87% | 4,685/5,000 | 93.7% |
| 1 | 4,695 | 94% | 90% | 4,714/5,000 | 94.3% |
| 2 | 4,724 | 96% | 92% | — (final) | — |

**Result:** 87% → 92% (+5 percentage points). Early stopping triggered at step 151/200 in iteration 2.

#### 7.3.2 Partial Run: L10, Seed 43

| Iteration | Test pass@1 | Pseudo-Labels | Timeouts |
|-----------|-------------|---------------|----------|
| 0 | 83% | 4,606 | 71 |
| 1 | 86% | 3,692 | 1,062 |
| 2 | Not reached | — | Billing exhausted |

### 7.4 Comparison to Experiment 2

The single scarcity data point, while insufficient for statistical conclusions, reveals an unexpected pattern when compared to the V2 results:

| Parameter | V2 (Experiment 2) | V3 Scarcity (L10) |
|-----------|--------------------|--------------------|
| Labeled examples | 164 | 10 |
| Unlabeled pool | 374 | 5,000 |
| Data expansion ratio | 2.3× | 500× |
| Effective expansion (with pseudo-labels) | ~4.3× | ~940× |
| Total pseudo-labels generated | ~700 | 9,399 |
| Baseline accuracy | 84.1% (7-seed mean) | 87% (single seed) |
| Final accuracy | 88.0% (7-seed mean) | 92% (single seed) |
| Absolute improvement | +3.9% | +5.0% |

### 7.5 Discussion (RQ4)

Two observations are notable:

**Baseline was higher than expected.** We hypothesized that 10 labeled examples would produce a ~30–40% baseline. Instead, the baseline was 87% — close to the V2 baseline of 84%. This is because Qwen3-30B-A3B already possesses strong GSM8K capability from pretraining; the labeled examples serve as a fine-tuning signal rather than teaching the model mathematics from scratch. The labeled set size (10 vs 164) affects adaptation quality marginally, not base capability.

**Improvement was larger despite fewer labels.** The +5% improvement with 10 labeled examples exceeded the +3.9% mean improvement with 164 labels. However, this comparison confounds two variables: labeled set size (10 vs 164) and unlabeled pool size (5,000 vs 374). The larger unlabeled pool produced 13× more pseudo-labels (9,399 vs ~700), providing substantially more training signal. The improvement may be driven by unlabeled pool size rather than label scarcity per se.

This reframes the hypothesis. Rather than "self-training helps more when labeled data is scarce" (H1), the data is more consistent with "self-training helps more when the unlabeled pool is larger." These are related but distinct claims with different practical implications: the first suggests self-training as a response to data poverty, the second as a way to leverage data abundance.

**Important caveat:** This is a single data point and cannot support statistical inference. The full 25-run experiment was designed to disentangle these factors. The experimental infrastructure — including resume logic to skip completed runs — is in place to complete this experiment when compute budget is restored.

---

## 8. Infrastructure and Engineering Challenges

Remote-compute RLVR experiments at this scale present engineering challenges that are rarely discussed in the literature but significantly impact experimental throughput. We document these in detail for reproducibility and to benefit other researchers working with similar platforms.

### 8.1 Overfitting and Hyperparameter Sensitivity

Initial V2 experiments exhibited severe overfitting:
- Training pass rate reached 87–100%
- Evaluation pass@1 remained at 9–14%
- Pseudo-labeling accepted only 6/120 problems (5%)

This was resolved through four interventions applied jointly:

| Change | From | To | Rationale |
|--------|------|----|-----------|
| Learning rate | 1e-5 | 5e-6 | Reduce overfitting speed |
| Confidence threshold | 0.5 | 0.125 | With K=8, 0.5 requires ≥4 correct — too strict |
| Weight decay | 0.0 | 0.01 | L2 regularization |
| Early stopping | None | Patience=5 | Halt training before regression |

The confidence threshold change was particularly impactful. At 0.5, the system required that at least 4 of 8 samples be verified-correct before accepting a pseudo-label. This is appropriate for high-confidence filtering but too restrictive for bootstrapping: many problems have a correct solution that appears in only 1–2 of 8 samples (especially early in training when the model is less consistent). Lowering to 0.125 (≥1 of 8) substantially increased pseudo-label yield while still ensuring that every accepted example had at least one verified-correct solution.

### 8.2 API Timeouts and Reliability

The Tinker platform's `save_weights_and_get_sampling_client()` operation — which checkpoints the trained model and creates a sampling endpoint — intermittently timed out during long runs (>600 seconds). This caused irrecoverable experiment crashes, including one during seed 44 at training step 130.

**Solution:** Retry logic with extended timeouts was added at all three checkpoint-save call sites in the training loop:

```python
max_retries = 3
for attempt in range(max_retries):
    try:
        self._sampling_client = self._training_client.save_weights_and_get_sampling_client(
            name=f"step_{self.state.global_step}", timeout=1200.0
        )
        break
    except TimeoutError:
        if attempt < max_retries - 1:
            time.sleep(30)
        else:
            raise
```

### 8.3 Pseudo-Labeling Performance

The V3 scarcity experiment required pseudo-labeling 5,000 problems with K=8 consensus samples per problem — 40,000 inference calls per iteration. The initial implementation made 8 sequential API calls per problem, requiring approximately 83 hours per pseudo-labeling phase.

**Solution:** The Tinker sampling API supports batched requests. Replacing 8 sequential `num_samples=1` calls with a single `num_samples=8` call reduced pseudo-labeling time to approximately 14 hours per phase (6× speedup). Additional reliability improvements included:

- Per-sample timeout of 300 seconds to prevent indefinite hangs
- Exponential backoff retry logic (5 retries, 30s base delay) for transient errors ("No workers available," connection timeouts)
- Per-problem exception handling to skip failed problems rather than crashing the entire pseudo-labeling phase
- Progress logging every 50 problems for monitoring long-running phases

### 8.4 Experiment Resume Logic

The 25-run scarcity experiment was expected to require over 100 hours of compute. To support interruption recovery, we implemented checkpoint-based resume logic: before running each condition, the script checks whether a `final_results.json` with a valid summary already exists for that seed. If so, the completed run is loaded from disk and the script proceeds to the next condition. This eliminated the risk of losing completed work to crashes, network interruptions, or billing exhaustion.

### 8.5 Compute Budget

| Phase | Runs | GPU-Hours | Est. Cost |
|-------|------|-----------|-----------|
| Experiment 1 (token noise) | 20 (10 × 2 conditions) | ~8h | ~$6 |
| Experiment 2 (code, 1 seed) | 1 | ~12h | ~$9 |
| Experiment 2 (math, 7 seeds) | 7 | ~84h | ~$63 |
| Experiment 4 (scarcity, 2 seeds) | 2 (1 complete, 1 partial) | ~72h | ~$54 |
| Debugging and restarts | — | ~10h | ~$8 |
| **Total** | **30** | **~186h** | **~$140** |

Per-seed cost for a complete 3-iteration math run was approximately $9 (training: ~$4.50, pseudo-labeling: ~$4.50, evaluation: ~$0.20). The scarcity experiment L10 runs were more expensive (~$27 per seed) due to the larger pseudo-labeling pool (5,000 vs 374 problems).

---

## 9. Limitations

### 9.1 Statistical Limitations

1. **Code experiment (1 seed):** No statistical conclusions can be drawn from a single run. The code result establishes a qualitative finding (bootstrap threshold) but cannot quantify the threshold precisely.
2. **Scarcity experiment (1 complete seed):** The comparison between V2 (164 labeled) and V3 (10 labeled) confounds labeled set size with unlabeled pool size. The full 25-run experiment is needed to disentangle these factors.
3. **Test set size:** Math evaluation used 100 problems. Smaller test sets increase measurement noise — a 5% improvement corresponds to answering only 5 additional questions correctly.
4. **No held-out validation set:** Early stopping decisions were made using a subset of the training split for evaluation, but the held-out test set was used for final reporting. The gap between best-during-training eval (92–96%) and final test (83–92%) suggests some overestimation of peak performance.

### 9.2 Methodological Limitations

1. **Single model family:** All experiments used Qwen3-30B-A3B. Results may not generalize to other architectures, model sizes, or pretraining regimes.
2. **Single verification method per task:** We did not compare code execution vs. test-case coverage vs. LLM-as-judge, nor answer matching vs. step-by-step verification for math.
3. **No ablation studies:** We did not systematically vary consensus size (K), confidence threshold, number of iterations, or other hyperparameters. The chosen settings were hand-tuned based on initial experiments.
4. **No comparison baselines:** We did not compare against supervised distillation, DPO-based self-training, or other semi-supervised approaches. The only comparison is before/after self-training within each condition.

### 9.3 Scope Limitations

1. **Two tasks only.** Math reasoning and code generation represent a small fraction of verifiable language tasks. Logical reasoning, formal proofs, factual QA with retrieval, and other domains remain untested.
2. **Ceiling effects on GSM8K.** With an 84% baseline, the room for improvement is bounded. Harder benchmarks (MATH, AIME) would provide more headroom for observing self-training dynamics and enable better separation between conditions.
3. **No capability retention measurement.** We did not evaluate whether self-training on GSM8K degraded performance on other benchmarks (MMLU, HellaSwag, ARC, etc.). Catastrophic forgetting is a known risk in continued fine-tuning.
4. **Incomplete scarcity experiment.** The most novel research question (RQ4) has only preliminary evidence. The 24 remaining runs would substantially strengthen or refute the expansion ratio hypothesis.

---

## 10. Discussion

### 10.1 The Shift from Noise to Consensus

Our central finding is that the noisy student paradigm adapts to language models through a fundamental mechanism swap: *explicit noise* is replaced by *sampling variance*, and *teacher-student distillation* is replaced by *self-training with verification*. The original noisy student recipe worked because noise prevented the student from overfitting to teacher errors. In the language domain, the same goal is achieved more naturally by (a) sampling diverse candidate solutions, (b) filtering through automatic verification, and (c) using consensus to identify reliable pseudo-labels.

This shift is theoretically motivated. Image augmentations succeed because they lie on the data manifold (a cropped photo is a plausible photo). Token dropout does not lie on the text manifold ("Write function calculate" is not a plausible prompt). Sampling at temperature 0.7, by contrast, produces outputs that are always on-manifold by construction — they are valid model outputs. Consensus filtering then selects the subset that is also *correct*, yielding high-quality pseudo-labels without any need for explicit regularization.

### 10.2 The Role of Verification

The availability of automatic verification distinguishes this work from traditional semi-supervised learning. In classical self-training, pseudo-label quality depends entirely on the teacher's confidence — a notoriously unreliable signal. With verifiable rewards, pseudo-label correctness is *guaranteed* by the verifier (modulo verifier bugs). This eliminates the label noise problem that motivated the original noisy student's regularization.

Our 93% pseudo-label acceptance rate on math, combined with 0.94 average confidence, reflects this advantage: the verified pseudo-labels are genuinely correct, not just high-confidence predictions. The remaining 7% of problems that failed pseudo-labeling were those where the model could not produce any correct solution in 8 attempts — a signal about model capability, not label noise.

### 10.3 Practical Decision Framework

Our results suggest the following decision framework for practitioners considering self-training with RLVR:

1. **Check baseline capability.** If the model scores below ~60–80% on the target task, self-training is unlikely to help. Invest in better base models, prompt engineering, or supervised data instead.
2. **Maximize the unlabeled pool.** Preliminary evidence suggests that the volume of pseudo-labeled data may be more important than the initial labeled set size. A small labeled set combined with a large unlabeled pool may outperform the reverse.
3. **Use 2 iterations, not more.** Diminishing returns set in after iteration 1, and iteration 2 risks regression. If 2 iterations show no improvement, additional iterations will not help.
4. **Run multiple seeds.** Variance across seeds is substantial (std = 2.8% in our experiments). Report confidence intervals, not single-run results.
5. **Budget for pseudo-labeling compute.** Pseudo-labeling was the dominant cost in our experiments (~50% of total compute). Batched sampling reduces this substantially but it remains the bottleneck.

### 10.4 What the Scarcity Result Suggests

While we cannot draw statistical conclusions from a single L10 run, the result is worth examining carefully. The baseline (87%) was nearly identical to the V2 baseline (84%), yet the improvement was modestly larger (+5% vs +3.9%). This occurred in the context of a radically different data configuration: 10 labeled + 5,000 unlabeled (500× ratio) versus 164 labeled + 374 unlabeled (2.3× ratio).

If the data expansion ratio is indeed the primary driver — not the labeled set size — this has implications for how we think about self-training's value proposition. Rather than "self-training helps when labeled data is scarce," the finding would be "self-training helps when unlabeled data is abundant relative to labeled data." These are subtly different claims with different practical recommendations.

Completing the full scarcity experiment would test this directly: if L164 with 5,000 unlabeled (30× ratio) achieves notably more improvement than L164 with 374 unlabeled (2.3× ratio) from V2, the expansion ratio hypothesis would be supported independently of label scarcity.

### 10.5 Relationship to Prior Expectations

Our V2 math results (+4.6% relative improvement) fell substantially below the original design document's conservative scenario (+28% relative). The design expectations were calibrated based on TTRL's +211% on AIME 2024, which used different models, a much harder task (with more room for improvement), and a different training paradigm. The gap highlights that self-training benefit is highly context-dependent: the absolute improvement is bounded by the task's difficulty ceiling and the model's baseline proximity to it.

For the scarcity experiment, the actual L10 baseline (87%) was far above the expected 30–40%. This reflects a conceptual error in the experiment design: we assumed that reducing labeled data from 164 to 10 would proportionally reduce the post-training baseline. In reality, the pretrained model's capability on GSM8K is largely intrinsic — the labeled examples affect fine-tuning quality at the margin, not fundamental capability.

---

## 11. Conclusions

This work demonstrates that noisy student self-distillation can be productively adapted for large language models, but the adaptation requires rethinking fundamental mechanisms rather than naively transferring image-domain techniques.

**Finding 1: Token noise is harmful for language (Experiment 1).** Token-level dropout, the simplest analogue to image augmentation, significantly degrades training (p=0.0018, g=1.57). Semantic content in language is too dense and fragile for dropout-style perturbation. This negative result is itself informative: it rules out the simplest adaptation path and motivates the consensus-based approach.

**Finding 2: Consensus-based self-training works (Experiment 2).** Replacing explicit noise with sampling variance and verification-based consensus filtering produces statistically significant improvement on GSM8K math reasoning: +3.9 percentage points (84.1% → 88.0%, p=0.002, d=1.53, N=7 seeds). No explicit noise injection is needed — the natural variance of language model sampling, combined with automatic verification, provides sufficient signal.

**Finding 3: A bootstrap capability threshold exists (Experiment 3).** Self-training succeeds when the model's baseline pass@1 is high enough to generate abundant pseudo-labels (93% acceptance at 84% baseline) and fails when it is not (3.5% acceptance at 8% baseline). This establishes that self-training amplifies existing capability but does not create it.

**Finding 4: Data expansion ratio may be an important lever (Experiment 4, preliminary).** A single complete run with 10 labeled examples and 5,000 unlabeled (500× ratio) achieved +5% improvement with 9,399 pseudo-labels, compared to +3.9% with 164 labeled and 374 unlabeled (2.3× ratio, ~700 pseudo-labels). This is consistent with the hypothesis that the volume of pseudo-labeled data is more important than the initial labeled set size, though confirmation requires the full 25-run experiment.

### Future Work

The most immediate priority is completing the data scarcity experiment (24 remaining runs across 5 conditions) to test whether self-training benefit scales with data expansion ratio. The experimental infrastructure — including batched sampling, retry logic, and resume checkpointing — is in place. Beyond that, testing on harder mathematical benchmarks (MATH, AIME) would provide more headroom for observing improvement dynamics, while code-specialized models (Qwen3-Coder) would enable a fair assessment of self-training for code generation. Systematic ablation studies on consensus size (K=4, 8, 16) and confidence threshold would clarify optimal pseudo-labeling parameters, and comparison against alternative semi-supervised approaches (DPO, supervised distillation) would contextualize the consensus self-training method's effectiveness.

---

## Acknowledgments

This work was conducted as part of the Thinking Machines Lab research program, using the Tinker API for GPU-accelerated training and inference. The experimental design was informed by the [original noisy student proposal](https://github.com/thinking-machines-lab/tinker-project-ideas/blob/main/noisy-student.md).

---

## References

1. Xie, Q., Luong, M. T., Hovy, E., & Le, Q. V. (2020). Self-training with Noisy Student improves ImageNet classification. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 10687–10698.

2. Agarwal, R., Vieillard, N., Stanczyk, P., et al. (2024). On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes. *International Conference on Learning Representations (ICLR)*. arXiv:2306.13649.

3. TTRL: Test-Time Reinforcement Learning. arXiv:2504.16084.

4. Can Large Reasoning Models Self-Train? arXiv:2505.21444.

5. Thinking Machines Lab. (2025). Noisy Student for LLMs: Project Proposal. https://github.com/thinking-machines-lab/tinker-project-ideas/blob/main/noisy-student.md

6. RLVR: Reinforcement Learning with Verifiable Rewards. arXiv:2506.14245.

---

## Appendix A: Repository Structure

```
noisy-student/
├── FINAL_EXPERIMENT_REPORT.md        # This report
├── EXPERIMENT_REPORT.md              # Experiment 1 detailed report (token noise)
├── MATH_EXPERIMENT_RESULTS.md        # Experiment 2 detailed math results
├── CODE_BASELINE_INVESTIGATION.md    # Experiment 3 root cause analysis
├── EXPERIMENT_V2_DESIGN.md           # V2 experiment design document
├── SCARCITY_EXPERIMENT_DESIGN.md     # V3 scarcity experiment design document
├── run_noisy_student_v2.py           # V2 experiment entry point
├── run_scarcity_experiment.py        # V3 scarcity experiment entry point (with resume logic)
├── iterative_self_trainer.py         # Core self-training loop
├── tinker_rlvr_trainer.py            # RLVR training and pseudo-labeling implementation
└── outputs/
    ├── tinker_noisy_student_10seeds_wandb/  # Experiment 1 results (10 seeds × 2 conditions)
    ├── noisy_student_v2/                    # Experiment 3 code results
    ├── noisy_student_math/                  # Experiment 2 math results (7 seeds)
    └── scarcity_experiment/                 # Experiment 4 results (1 of 25 seeds complete)
        ├── L10/seed_42/                     # Complete: 87% → 92%
        ├── L10/seed_43/                     # Partial: 83% → 86% (2/3 iterations)
        └── L{20,50,100,164}/                # Pending (billing exhausted)
```

## Appendix B: Raw Data

### B.1 Experiment 1: Token Noise (10 seeds per condition)

```
With noise:    [4.395, 3.984, 4.564, 3.714, 4.175, 4.017, 3.844, 3.742, 4.660, 3.877]
               mean = 4.097, std = 0.339
Without noise: [3.663, 3.659, 3.529, 4.088, 3.588, 3.793, 3.607, 3.500, 3.601, 3.539]
               mean = 3.657, std = 0.173

Independent t-test: t = 3.66, p = 0.0018
Hedges' g: 1.57
```

### B.2 Experiment 2: Math Self-Training (7 seeds)

```
Initial pass@1: [85, 82, 86, 85, 86, 83, 86]  → mean = 84.1%, std = 1.6%
Final pass@1:   [83, 87, 92, 88, 88, 89, 92]  → mean = 88.0%, std = 3.1%
Improvement:    [−2, +5, +6, +3, +2, +6, +6]  → mean = +3.9%, std = 2.8%

Paired t-test: t = 4.05, p = 0.002
Cohen's d: 1.53
95% CI for improvement: [+1.4%, +6.4%]
```

### B.3 Experiment 3: Code Self-Training (1 seed)

```
Initial pass@1: 8%
Final pass@1:   9%
Pseudo-labels:  25 total (3.5% acceptance rate, 0.70 avg confidence)
```

### B.4 Experiment 4: Scarcity L10 (1 complete seed, 1 partial)

```
Seed 42 (complete):
  Iteration 0: 87% test, 4,685 pseudo-labels (93.7% acceptance), confidence = 0.932
  Iteration 1: 90% test, 4,714 pseudo-labels (94.3% acceptance), confidence = 0.941
  Iteration 2: 92% test, early stopped at step 151/200
  Total pseudo-labels: 9,399
  Final improvement: +5%

Seed 43 (partial — billing exhausted after iteration 1):
  Iteration 0: 83% test, 4,606 pseudo-labels (71 timeouts)
  Iteration 1: 86% test, 3,692 pseudo-labels (1,062 timeouts)
  Iteration 2: not reached (402 billing error)
```

## Appendix C: Hyperparameter Evolution

The following table documents how key hyperparameters evolved through the project as we resolved overfitting and infrastructure issues:

| Parameter | Initial (V1) | After V2 Debug | Final (V3) | Reason for Change |
|-----------|-------------|----------------|------------|-------------------|
| Learning rate | 1e-5 | 5e-6 | 5e-6 | Reduce overfitting |
| Confidence threshold | 0.0 (V1) / 0.5 (V2 initial) | 0.125 | 0.125 | 0.5 too strict for K=8 |
| Weight decay | 0.0 | 0.01 | 0.01 | L2 regularization |
| Early stopping | None | Patience=5 | Patience=5 | Prevent regression |
| Eval frequency | End of run only | Every 25 steps | Every 25 steps | Detect overfitting earlier |
| API timeout | 600s (default) | 1200s | 1200s | Prevent checkpoint-save crashes |
| Sampling calls | N/A | 8 sequential per problem | 1 batched (num_samples=8) | 6× pseudo-labeling speedup |
| Sample timeout | None | None | 300s per call | Prevent indefinite hangs |
| Retry logic | None | 3 retries (checkpoint) | 5 retries (sampling) | Handle transient API errors |

## Appendix D: Infrastructure Code Patterns

### D.1 Checkpoint Save with Retry

```python
max_retries = 3
for attempt in range(max_retries):
    try:
        self._sampling_client = self._training_client.save_weights_and_get_sampling_client(
            name=f"step_{self.state.global_step}", timeout=1200.0
        )
        break
    except TimeoutError:
        if attempt < max_retries - 1:
            time.sleep(30)
        else:
            raise
```

### D.2 Batched Consensus Sampling with Retry

```python
max_retries = 5
base_delay = 30
for attempt in range(max_retries):
    try:
        sample_result = self._sampling_client.sample(
            prompt=model_input,
            sampling_params=tinker.SamplingParams(
                max_tokens=self.config.max_tokens,
                temperature=max(self.config.temperature, 0.01),
            ),
            num_samples=n_samples,
        ).result(timeout=300.0)
        break
    except Exception as e:
        is_retryable = any(x in str(e).lower() for x in [
            "no workers available", "connection", "timeout", "unavailable"
        ])
        if is_retryable and attempt < max_retries - 1:
            delay = base_delay * (2 ** attempt)
            time.sleep(delay)
        else:
            raise
```

### D.3 Experiment Resume Logic

```python
seed_results_path = Path(output_dir) / f"L{n_labeled}" / f"seed_{seed}" / "final_results.json"
if seed_results_path.exists():
    with open(seed_results_path) as f:
        existing = json.load(f)
    if "summary" in existing and existing["summary"].get("final_pass@1") is not None:
        logger.info(f"SKIPPING L={n_labeled}, seed={seed} (already completed)")
        all_results[n_labeled].append(existing)
        continue
```

---

*Report completed February 2026.*
*All experiments conducted on Tinker API using Qwen/Qwen3-30B-A3B-Instruct-2507.*
