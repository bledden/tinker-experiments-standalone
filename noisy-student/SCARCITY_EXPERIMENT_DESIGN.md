# Noisy Student V3: Data Scarcity Experiment

**Status:** Ready to Run
**Estimated Cost:** ~$50-100
**Estimated Time:** ~100 hours (can run in parallel)

---

## 1. Motivation

The V2 experiment produced a statistically significant but practically modest result:
- **+4% improvement** (84% → 88%)
- **p = 0.002** (significant)

However, this tested the *easy case*: plenty of labeled data (164 examples), high baseline (84%). The original Thinking Machines proposal was about **bootstrapping limited labeled data**. We never actually tested that.

### The Problem with V2

| What We Tested | What the Proposal Asked |
|----------------|------------------------|
| 164 labeled examples | "Limited labeled data" |
| 2.3x data expansion (164 → 538) | 10-100x expansion |
| 84% baseline | Lower baseline where improvement matters |

### The Opportunity

If self-training helps MORE when data is scarce, that's a publishable finding:
> "Self-training benefit scales inversely with labeled data availability"

This tells practitioners **when** to use self-training — not just that it works.

---

## 2. Research Questions

**Primary:** Does self-training benefit increase as labeled data decreases?

**Secondary:**
1. What is the minimum labeled data needed for effective self-training?
2. Is there a "sweet spot" where self-training provides maximum ROI?
3. Does the relationship hold across different baseline capability levels?

---

## 3. Experimental Design

### 3.1 Conditions

| Condition | Labeled | Unlabeled | Ratio | Expected Baseline | Expected Improvement |
|-----------|---------|-----------|-------|-------------------|---------------------|
| L10 | 10 | 5000 | 500x | ~30-40% | +15-25%? |
| L20 | 20 | 5000 | 250x | ~45-55% | +10-20%? |
| L50 | 50 | 5000 | 100x | ~60-70% | +8-15%? |
| L100 | 100 | 5000 | 50x | ~75-80% | +5-10%? |
| L164 | 164 | 5000 | 30x | ~84% | +4% (observed) |

### 3.2 Statistical Design

- **Seeds per condition:** 5 (minimum for reliable statistics)
- **Total runs:** 25
- **Significance threshold:** α = 0.05
- **Effect size target:** d > 0.5 (medium effect)

### 3.3 Metrics

**Per condition:**
- Initial pass@1 (baseline)
- Final pass@1 (after 3 iterations)
- Absolute improvement (Δ)
- Relative improvement (Δ / baseline)
- Paired t-test p-value
- Cohen's d effect size

**Cross-condition:**
- Pearson correlation: labeled size vs improvement
- Pearson correlation: baseline vs improvement
- Regression: improvement = f(labeled size, baseline)

---

## 4. Hypotheses

### H1: Inverse Relationship (Primary)
> Self-training improvement correlates negatively with labeled data size.

**Evidence needed:** r < -0.5 with p < 0.05

### H2: Baseline Dependency
> Improvement correlates negatively with baseline capability.

**Evidence needed:** r < -0.5 with p < 0.05

### H3: Minimum Viable Data
> There exists a minimum labeled data threshold below which self-training fails.

**Evidence needed:** One or more conditions show no significant improvement or regression.

---

## 5. Expected Outcomes

### Optimistic Scenario
```
L10:  35% → 55%  (+20%)
L20:  50% → 65%  (+15%)
L50:  65% → 78%  (+13%)
L100: 78% → 86%  (+8%)
L164: 84% → 88%  (+4%)

Correlation (size vs improvement): r = -0.95
```

**Story:** "Self-training provides 5x more benefit with 16x less data"

### Conservative Scenario
```
L10:  30% → 35%  (+5%)  [too sparse for consensus]
L20:  45% → 55%  (+10%)
L50:  65% → 73%  (+8%)
L100: 78% → 84%  (+6%)
L164: 84% → 88%  (+4%)

Correlation (size vs improvement): r = -0.7
```

**Story:** "Self-training benefit increases with data scarcity, but requires minimum capability"

### Null Scenario
```
L10:  30% → 28%  (-2%)  [collapse]
L20:  45% → 47%  (+2%)
L50:  65% → 68%  (+3%)
L100: 78% → 82%  (+4%)
L164: 84% → 88%  (+4%)

Correlation (size vs improvement): r = -0.2 (not significant)
```

**Story:** "Self-training provides consistent ~4% regardless of data availability"

---

## 6. Risk Mitigation

### Risk 1: Extreme Scarcity Collapse
**Concern:** With only 10-20 examples, the model may not learn enough to generate useful pseudo-labels.

**Mitigation:**
- Lower confidence threshold (0.125 allows single-sample acceptance)
- If L10 fails, the "minimum viable data" finding is still valuable

### Risk 2: High Variance at Low Data
**Concern:** Small labeled sets may have high variance due to example selection.

**Mitigation:**
- 5 seeds per condition
- Report confidence intervals
- If variance is too high, run more seeds

### Risk 3: Pseudo-label Quality
**Concern:** With weak baseline, pseudo-labels may be noisy/incorrect.

**Mitigation:**
- Track pseudo-label acceptance rate per condition
- If acceptance rate drops below 20%, that's a finding about minimum capability

---

## 7. Implementation Details

### Run Command
```bash
# Full experiment (~100 hours, ~$80)
python run_scarcity_experiment.py

# Quick test (~5 hours, ~$5)
python run_scarcity_experiment.py --quick

# Single condition test
python run_scarcity_experiment.py --labeled 20 --n-seeds 1
```

### Output Structure
```
outputs/scarcity_experiment/
├── experiment_config.json     # Experiment parameters
├── progress.json              # Intermediate results (checkpointing)
├── final_results.json         # Complete results with statistics
├── L10/
│   ├── seed_42/
│   │   ├── final_results.json
│   │   └── iteration_*.json
│   ├── seed_43/
│   └── ...
├── L20/
├── L50/
├── L100/
└── L164/
```

### Key Modifications from V2
1. `max_labeled` parameter varies across conditions (10, 20, 50, 100, 164)
2. `max_unlabeled` increased to 5000 (from 374)
3. Cross-condition statistical analysis added
4. Per-condition checkpointing for long runs

---

## 8. Analysis Plan

### Step 1: Per-Condition Statistics
For each labeled condition (L10, L20, L50, L100, L164):
- Mean ± std for baseline, final, improvement
- Paired t-test: is improvement > 0?
- Effect size (Cohen's d)
- 95% CI for improvement

### Step 2: Cross-Condition Analysis
- Scatter plot: labeled size vs mean improvement
- Scatter plot: baseline vs mean improvement
- Pearson correlation with significance test
- Linear regression: improvement ~ labeled_size + baseline

### Step 3: Findings Summary
- Does inverse relationship hold? (H1)
- Is there a minimum viable data threshold? (H3)
- What's the ROI curve for self-training?

---

## 9. Publication Potential

### If H1 Confirmed (Inverse Relationship)
**Title:** "When to Use Self-Training: A Data Scarcity Analysis"

**Contribution:** Quantitative relationship between data availability and self-training benefit. Practitioners can use this to decide whether self-training is worth the compute cost given their labeled data budget.

### If H3 Confirmed (Minimum Threshold)
**Title:** "Bootstrapping from Scarcity: Limits of Self-Training for LLMs"

**Contribution:** Identifies the minimum labeled data required for effective self-training. Important for low-resource scenarios.

### If Null Result
**Contribution:** Self-training benefit is independent of data availability in the tested range. Still useful for understanding the technique's behavior.

---

## 10. Timeline

| Day | Activity |
|-----|----------|
| 1 | Run L10 condition (5 seeds, ~20 hours) |
| 2 | Run L20 condition (5 seeds, ~20 hours) |
| 3 | Run L50 condition (5 seeds, ~20 hours) |
| 4 | Run L100 condition (5 seeds, ~20 hours) |
| 5 | Run L164 condition (5 seeds, ~20 hours) |
| 6 | Analysis and write-up |

**Note:** Days can overlap if running multiple conditions in parallel or using background execution.

---

## 11. Cost Breakdown

| Component | Per Run | Total (25 runs) |
|-----------|---------|-----------------|
| Training (3 iterations × 200 steps) | ~$1.50 | ~$37.50 |
| Pseudo-labeling (5000 × 8 samples × 2 iter) | ~$1.50 | ~$37.50 |
| Evaluation | ~$0.20 | ~$5.00 |
| **Total** | **~$3.20** | **~$80** |

---

## 12. Success Criteria

### Minimum Viable Result
- At least 4/5 conditions complete successfully
- Cross-condition correlation is statistically significant (p < 0.05)
- Results are interpretable and tell a coherent story

### Ideal Result
- All 5 conditions complete
- Strong negative correlation (r < -0.7)
- Clear "sweet spot" identified for self-training ROI
- Publishable as standalone finding or combined with V2 results

---

## References

1. [Thinking Machines Lab Proposal](https://github.com/thinking-machines-lab/tinker-project-ideas/blob/main/noisy-student.md)
2. Xie et al. (2020). Self-training with Noisy Student. CVPR.
3. TTRL: Test-Time Reinforcement Learning (arXiv:2504.16084)
4. Our V2 experiment results (FINAL_EXPERIMENT_REPORT.md)
