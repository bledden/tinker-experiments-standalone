# Noisy Student v2: RLVR with Iterative Self-Training

**Status:** Design Document
**Based On:** [Thinking Machines Lab Proposal](https://github.com/thinking-machines-lab/tinker-project-ideas/blob/main/noisy-student.md)

---

## 1. Core Hypothesis

> Semi-supervised learning via iterative self-training can bootstrap limited labeled data into effective utilization of larger unlabeled datasets when combined with reinforcement learning and verifiable rewards.

**Key Insight:** Explicit noise injection (dropout, token perturbation) is unnecessary because:
- **Student noise:** Sampling introduces natural variability
- **Target denoising:** Consensus/majority voting reduces pseudo-label noise

---

## 2. Experimental Design

### 2.1 Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    ITERATIVE SELF-TRAINING                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
│  │   Labeled    │───►│  RL Training │───►│   Improved   │      │
│  │   Dataset    │    │  (Verifiable │    │    Model     │      │
│  │   (small)    │    │   Rewards)   │    │              │      │
│  └──────────────┘    └──────────────┘    └──────┬───────┘      │
│                                                  │              │
│                                                  ▼              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
│  │  Unlabeled   │───►│  Consensus   │───►│   Pseudo-    │      │
│  │   Dataset    │    │  Labeling    │    │   Labels     │      │
│  │   (large)    │    │  (N samples) │    │              │      │
│  └──────────────┘    └──────────────┘    └──────┬───────┘      │
│                                                  │              │
│                                                  ▼              │
│  ┌──────────────────────────────────────────────────────┐      │
│  │              Combined Dataset                         │      │
│  │         (Labeled + High-Confidence Pseudo)           │      │
│  └──────────────────────────────────┬───────────────────┘      │
│                                 │                               │
│                                 ▼                               │
│  ┌──────────────────────────────────────────────────────┐      │
│  │                  RL Training Cycle                    │      │
│  │              (Repeat with relabeling)                │      │
│  └──────────────────────────────────────────────────────┘      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 Algorithm

```python
def noisy_student_rlvr(
    labeled_data: List[Example],      # Small labeled dataset
    unlabeled_data: List[Prompt],     # Large unlabeled corpus
    n_iterations: int = 3,            # Self-training cycles
    n_consensus_samples: int = 8,     # Samples for majority voting
    confidence_threshold: float = 0.8, # Pseudo-label filter
):
    model = initialize_student_model()

    for iteration in range(n_iterations):
        # Phase 1: RL on labeled data (or combined data after iter 0)
        if iteration == 0:
            train_data = labeled_data
        else:
            train_data = labeled_data + pseudo_labeled_data

        model = rl_train_with_verifiable_rewards(
            model=model,
            data=train_data,
            reward_fn=run_tests_and_verify,  # Code execution / math check
        )

        # Phase 2: Generate pseudo-labels via consensus
        pseudo_labeled_data = []
        for prompt in unlabeled_data:
            # Sample N times from model
            samples = [model.generate(prompt) for _ in range(n_consensus_samples)]

            # Verify each sample
            verified = [(s, verify(s)) for s in samples]

            # Majority voting on verified-correct samples
            correct_samples = [s for s, v in verified if v]
            if len(correct_samples) >= n_consensus_samples * confidence_threshold:
                consensus = majority_vote(correct_samples)
                pseudo_labeled_data.append((prompt, consensus))

        # Phase 3: Optionally relabel all data with improved model
        if iteration > 0:
            pseudo_labeled_data = relabel_with_consensus(model, unlabeled_data)

    return model
```

---

## 3. Task Selection

### 3.1 Primary: Code Generation (Verifiable via Execution)

**Rationale:** Code has deterministic correctness—run tests, check output.

| Dataset | Size | Verification |
|---------|------|--------------|
| **Labeled** | HumanEval (164 problems) | Unit tests |
| **Unlabeled** | MBPP train (374 problems, hide solutions) | Unit tests |
| **Eval** | MBPP test (500 problems) | Unit tests |

**Reward Function:**
```python
def code_reward(solution: str, problem: dict) -> float:
    """Execute solution against test cases in sandboxed environment."""
    result = sandbox.run_with_tests(
        code=solution,
        test_code=problem["test_code"],
        timeout=5.0
    )
    return 1.0 if result.all_passed else 0.0
```

### 3.2 Alternative: Math Reasoning (Verifiable via Answer Check)

| Dataset | Size | Verification |
|---------|------|--------------|
| **Labeled** | GSM8K train subset (500) | Final answer match |
| **Unlabeled** | GSM8K train remainder (7k) | Final answer match |
| **Eval** | GSM8K test (1.3k) | Final answer match |

**Reward Function:**
```python
def math_reward(solution: str, problem: dict) -> float:
    predicted = extract_final_answer(solution)
    return 1.0 if predicted == problem["answer"] else 0.0
```

---

## 4. Consensus Labeling Strategy

### 4.1 Majority Voting with Verification

```python
def consensus_label(model, prompt, n_samples=8, verify_fn=None):
    """Generate pseudo-label via verified majority voting."""
    samples = []
    for _ in range(n_samples):
        response = model.generate(prompt, temperature=0.7)
        if verify_fn:
            is_correct = verify_fn(response)
            if is_correct:
                samples.append(response)
        else:
            samples.append(response)

    if len(samples) < n_samples // 2:
        return None  # Low confidence, skip

    # Cluster similar responses, return most common
    return majority_vote(samples)
```

### 4.2 Confidence Filtering

Only include pseudo-labels where:
- **Verification rate** >= 80% (6/8 samples pass tests)
- **Consensus strength** >= 60% (majority cluster has >=60% of samples)

---

## 5. RL Training Configuration

### 5.1 Algorithm: REINFORCE with Baseline

```python
def rl_step(model, prompt, reward_fn):
    # Sample from model (this is the "noise" - natural sampling variance)
    response = model.generate(prompt, temperature=0.7)

    # Get verifiable reward
    reward = reward_fn(response)

    # Compute policy gradient
    log_prob = model.log_prob(response | prompt)
    baseline = running_mean(rewards)
    advantage = reward - baseline

    loss = -log_prob * advantage
    return loss
```

### 5.2 Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| **Learning Rate** | 5e-6 | Lowered from 1e-5 to prevent overfitting |
| **LoRA Rank** | 32 | Balance capacity vs. efficiency |
| **Temperature** | 0.7 | Exploration-exploitation balance |
| **Batch Size** | 8 | Memory constraints |
| **Steps per Iteration** | 200 | Reduced with early stopping to prevent overfitting |
| **Consensus Samples** | 8 | Statistical robustness |
| **Confidence Threshold** | 0.125 | Lowered from 0.5 - higher thresholds filtered too aggressively |
| **Weight Decay** | 0.01 | Regularization to prevent overfitting |
| **Early Stopping Patience** | 5 | Stop if no eval improvement for 5 checks |

### 5.2 Overfitting Prevention (Added after v1 experiments)

Initial experiments showed severe overfitting:
- Training pass rate: 87-100%
- Eval pass@1: stuck at 9-14%
- Pseudo-labeling too sparse: "Labeled 6/120 problems (skipped 114 low confidence)"

**Fixes applied:**
1. **Lower learning rate (5e-6)** - RL gradients are noisy; slower learning prevents overfitting
2. **Lower confidence threshold (0.125)** - With 8 samples, 0.5 required 4 verified samples (too strict)
3. **Weight decay (0.01)** - L2 regularization to prevent large weights
4. **Early stopping** - Stop training if eval doesn't improve for 5 evaluation cycles
5. **More frequent eval (every 25 steps)** - Catch overfitting earlier

---

## 6. Experimental Conditions

### 6.1 Main Comparison

| Condition | Description |
|-----------|-------------|
| **Baseline** | RL on labeled data only (no self-training) |
| **RLVR-ST-1** | 1 iteration of self-training |
| **RLVR-ST-3** | 3 iterations of self-training |
| **Supervised-ST** | Replace RL with supervised distillation (ablation) |

### 6.2 Ablations

1. **Consensus size:** N = {4, 8, 16} samples
2. **Confidence threshold:** theta = {0.5, 0.7, 0.9}
3. **Relabeling:** With vs. without relabeling in later iterations

---

## 7. Metrics

### 7.1 Primary: Pass@1 on Held-Out Test Set

```python
def pass_at_1(model, test_problems):
    correct = 0
    for problem in test_problems:
        solution = model.generate(problem["prompt"], temperature=0.0)
        if verify(solution, problem):
            correct += 1
    return correct / len(test_problems)
```

### 7.2 Secondary Metrics

| Metric | Purpose |
|--------|---------|
| **Pass@10** | Sampling efficiency |
| **Pseudo-label acceptance rate** | Data expansion effectiveness |
| **Iteration-over-iteration improvement** | Learning dynamics |
| **Reward hacking detection** | Monitor for collapse (per arXiv:2505.21444) |

### 7.3 Reward Hacking Monitoring

```python
def detect_reward_hacking(model, iteration):
    """Check for signs of reward hacking / collapse."""
    # Sample solutions for held-out validation set
    val_pass_rate = evaluate(model, validation_set)

    # Check for format exploitation
    format_diversity = measure_response_diversity(model)

    # Alert if validation drops while training reward stays high
    if val_pass_rate < previous_val_pass_rate * 0.9:
        logger.warning(f"Potential reward hacking at iteration {iteration}")
        return True
    return False
```

---

## 8. Statistical Rigor

### 8.1 Replication

- **Seeds:** 5 per condition (pilot), 10 for final
- **Confidence intervals:** 95% with t-distribution
- **Significance testing:** Independent t-test with Holm-Bonferroni correction

### 8.2 Power Analysis

For detecting a medium effect (d=0.5) with 80% power:
- Required N ~ 34 per group
- With 10 seeds x 3 iterations = 30 measurements (marginal)
- Recommend 15 seeds for publishable results

---

## 9. Implementation Plan

### Phase 1: Infrastructure (Day 1-2)

- [ ] Implement `RLTrainer` with REINFORCE
- [ ] Implement `VerifiableRewardFn` for code execution
- [ ] Implement `ConsensusPseudoLabeler`
- [ ] Set up HumanEval/MBPP data pipeline

### Phase 2: Baseline Experiments (Day 3-4)

- [ ] Run RL-only baseline (no self-training)
- [ ] Validate reward function correctness
- [ ] Tune hyperparameters on small scale

### Phase 3: Self-Training Experiments (Day 5-7)

- [ ] Run 1-iteration self-training
- [ ] Run 3-iteration self-training
- [ ] Monitor for reward hacking

### Phase 4: Analysis (Day 8)

- [ ] Statistical comparison
- [ ] Ablation studies
- [ ] Write-up

### Checkpointing and Resume

The experiment supports automatic checkpointing to handle interruptions (API errors, credit exhaustion, etc.).

**Automatic Resume:**
```bash
# If interrupted, simply re-run the same command
python run_noisy_student_v2.py

# The experiment will:
# 1. Load checkpoint from outputs/noisy_student_v2/checkpoint.json
# 2. Skip completed iterations
# 3. Restore pseudo-labeled data from previous iterations
# 4. Continue training from where it left off
```

**Checkpoint Details:**
- Saved to: `{output_dir}/checkpoint.json`
- Contains: completed iterations, iteration results, pseudo-labeled data
- Updated after each iteration completes

**To restart from scratch:**
```bash
rm outputs/noisy_student_v2/checkpoint.json
python run_noisy_student_v2.py
```

---

## 10. Expected Outcomes

### 10.1 Optimistic Scenario

Following TTRL results (+211% on AIME), we expect:
- **Labeled-only baseline:** ~30% pass@1
- **RLVR-ST-3:** ~50% pass@1 (+67% relative improvement)

### 10.2 Conservative Scenario

Given shorter training and smaller model:
- **Labeled-only baseline:** ~25% pass@1
- **RLVR-ST-3:** ~32% pass@1 (+28% relative improvement)

### 10.3 Null Result

If self-training provides no benefit:
- Both conditions: ~25-30% pass@1
- Would suggest task/scale limitations

---

## 11. Risks and Mitigations

| Risk | Likelihood | Mitigation |
|------|------------|------------|
| **Reward hacking** | Medium | Monitor validation set, early stopping |
| **Pseudo-label noise** | Medium | High confidence threshold, verification |
| **Computational cost** | High | Start with small scale, LoRA for efficiency |
| **Tinker API limits** | Medium | Batch requests, caching |

---

## 12. Differences from V1 Experiment

| Aspect | V1 (Completed) | V2 (Proposed) |
|--------|----------------|---------------|
| **Training** | Supervised distillation | RL with verifiable rewards |
| **Noise** | Token dropout (destructive) | Sampling variance (natural) |
| **Pseudo-labels** | Single teacher, no filtering | Consensus voting with verification |
| **Metric** | Training loss | Pass@1 on held-out test |
| **Iterations** | Single pass | 3 self-training cycles |

---

## Appendix A: Code Skeleton

```python
# run_noisy_student_v2.py

class NoisyStudentRLVR:
    def __init__(self, config: ExperimentConfig):
        self.model = TinkerModel(config.student_model)
        self.reward_fn = CodeExecutionReward()
        self.labeler = ConsensusPseudoLabeler(
            n_samples=config.n_consensus_samples,
            threshold=config.confidence_threshold,
        )

    def run(self, labeled_data, unlabeled_data, n_iterations=3):
        results = []

        for iteration in range(n_iterations):
            # RL training
            self.model = self.rl_train(
                data=labeled_data if iteration == 0 else combined_data,
                steps=self.config.steps_per_iteration,
            )

            # Evaluate
            metrics = self.evaluate(self.test_data)
            results.append(metrics)

            # Check for reward hacking
            if self.detect_collapse(metrics):
                logger.warning("Early stopping due to potential collapse")
                break

            # Generate pseudo-labels
            pseudo_labels = self.labeler.label(self.model, unlabeled_data)
            combined_data = labeled_data + pseudo_labels

            # Optionally relabel
            if self.config.relabel:
                combined_data = self.relabel_all(combined_data)

        return results
```

---

## Appendix B: Tinker SDK Integration

The experiment will use the Tinker SDK for:
1. **Model hosting:** Student and teacher models
2. **RL training:** Policy gradient updates via training API
3. **Sampling:** Temperature-controlled generation for consensus
4. **Evaluation:** Sandboxed code execution for verification

Key API calls:
- `tinker.train(model, data, reward_fn)` - RL training loop
- `tinker.sample(model, prompt, n, temp)` - Multi-sample generation
- `tinker.evaluate(code, tests)` - Sandboxed execution

---

## References

1. [Thinking Machines Lab Proposal](https://github.com/thinking-machines-lab/tinker-project-ideas/blob/main/noisy-student.md)
2. Xie et al. (2020). Self-training with Noisy Student. CVPR.
3. RLVR: Reinforcement Learning with Verifiable Rewards (arXiv:2506.14245)
4. Can Large Reasoning Models Self-Train? (arXiv:2505.21444)
5. TTRL: Test-Time Reinforcement Learning (arXiv:2504.16084)
