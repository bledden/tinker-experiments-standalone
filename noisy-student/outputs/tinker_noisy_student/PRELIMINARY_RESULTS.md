# Noisy Student Experiment - Preliminary Results

**Date**: 2025-12-19
**Status**: Quick test complete, full experiment pending

## Quick Test Configuration
- **Seeds**: 3 (insufficient for academic rigor)
- **Steps per seed**: 50
- **Prompts**: 30
- **Model**: Qwen/Qwen3-4B-Instruct-2507 (student)
- **Teacher**: Qwen/Qwen3-30B-A3B

## Results

| Condition | Mean Final Loss | Std Dev | 95% CI |
|-----------|-----------------|---------|--------|
| with_noise | 121.86 | 3.89 | [112.2, 131.5] |
| without_noise | 115.38 | 2.42 | [109.4, 121.4] |

### Statistical Comparison
- **Test**: Independent t-test
- **t-statistic**: 2.45
- **p-value**: 0.071 (not significant at α=0.05)
- **Effect size (Hedges' g)**: 1.60 (large)

## Preliminary Finding

**Surprising result**: Without noise achieved lower loss than with noise.

This contradicts the original Noisy Student paper (Xie et al., 2019), but that paper used:
- Image domain (not LLM)
- Different augmentations (RandAugment, stochastic depth)

For LLMs, the noise types tested (token masking, dropout) may not provide the same regularization benefit.

## Limitations
1. **Only 3 seeds** - insufficient for statistical significance
2. **Only tested consensus voting** - spec asks for method comparison
3. **No noise ablation** - didn't isolate dropout vs token masking effects

## Next Steps
1. Run full experiment with 10 seeds (academic minimum)
2. Compare pseudo-labeling methods (consensus, LLM-as-judge, sequential council)
3. Noise ablation study (dropout only, token masking only, full noise)

---
*Preliminary results - do not cite*
