"""
Statistical utilities for academic-quality experiment reporting.

Provides:
- Confidence intervals (bootstrap and t-distribution)
- Effect sizes (Cohen's d, Hedges' g)
- Hypothesis testing (t-tests, Mann-Whitney U, Wilcoxon)
- Multiple comparison corrections (Bonferroni, Holm-Bonferroni)
- Power analysis
- Result formatting for papers
"""

import numpy as np
from scipy import stats
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass, field
import json
import warnings


@dataclass
class StatisticalResult:
    """Container for statistical test results."""
    mean: float
    std: float
    n: int
    ci_lower: float
    ci_upper: float
    ci_level: float = 0.95

    def __str__(self) -> str:
        return f"{self.mean:.4f} ± {self.std:.4f} (95% CI: [{self.ci_lower:.4f}, {self.ci_upper:.4f}], n={self.n})"

    def to_dict(self) -> dict:
        return {
            "mean": self.mean,
            "std": self.std,
            "n": self.n,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "ci_level": self.ci_level,
        }

    def to_latex(self, precision: int = 3) -> str:
        """Format for LaTeX tables."""
        return f"${self.mean:.{precision}f} \\pm {self.std:.{precision}f}$"


@dataclass
class ComparisonResult:
    """Container for statistical comparison results."""
    test_name: str
    statistic: float
    p_value: float
    effect_size: float
    effect_size_name: str
    significant: bool
    alpha: float = 0.05
    interpretation: str = ""

    def __str__(self) -> str:
        sig = "significant" if self.significant else "not significant"
        return (
            f"{self.test_name}: statistic={self.statistic:.4f}, p={self.p_value:.4f} ({sig}), "
            f"{self.effect_size_name}={self.effect_size:.4f}"
        )

    def to_dict(self) -> dict:
        return {
            "test_name": self.test_name,
            "statistic": self.statistic,
            "p_value": self.p_value,
            "effect_size": self.effect_size,
            "effect_size_name": self.effect_size_name,
            "significant": self.significant,
            "alpha": self.alpha,
            "interpretation": self.interpretation,
        }


def compute_statistics(
    values: List[float],
    ci_level: float = 0.95,
) -> StatisticalResult:
    """
    Compute descriptive statistics with confidence intervals.

    Args:
        values: List of observed values
        ci_level: Confidence level (default 0.95 for 95% CI)

    Returns:
        StatisticalResult with mean, std, and CI
    """
    values = np.array(values)
    n = len(values)

    if n < 2:
        warnings.warn(f"Only {n} sample(s) - CI may be unreliable")
        return StatisticalResult(
            mean=float(np.mean(values)),
            std=0.0,
            n=n,
            ci_lower=float(np.mean(values)),
            ci_upper=float(np.mean(values)),
            ci_level=ci_level,
        )

    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1))  # Sample std (Bessel's correction)
    sem = std / np.sqrt(n)  # Standard error of mean

    # t-distribution CI
    t_crit = stats.t.ppf((1 + ci_level) / 2, df=n - 1)
    ci_lower = mean - t_crit * sem
    ci_upper = mean + t_crit * sem

    return StatisticalResult(
        mean=mean,
        std=std,
        n=n,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        ci_level=ci_level,
    )


def bootstrap_ci(
    values: List[float],
    ci_level: float = 0.95,
    n_bootstrap: int = 10000,
    statistic: str = "mean",
) -> Tuple[float, float]:
    """
    Compute bootstrap confidence interval.

    More robust for small samples or non-normal distributions.

    Args:
        values: List of observed values
        ci_level: Confidence level
        n_bootstrap: Number of bootstrap samples
        statistic: "mean", "median", or callable

    Returns:
        (ci_lower, ci_upper)
    """
    values = np.array(values)
    n = len(values)

    if statistic == "mean":
        stat_fn = np.mean
    elif statistic == "median":
        stat_fn = np.median
    else:
        stat_fn = statistic

    # Generate bootstrap samples
    bootstrap_stats = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(values, size=n, replace=True)
        bootstrap_stats.append(stat_fn(sample))

    # Percentile method
    alpha = 1 - ci_level
    ci_lower = np.percentile(bootstrap_stats, alpha / 2 * 100)
    ci_upper = np.percentile(bootstrap_stats, (1 - alpha / 2) * 100)

    return float(ci_lower), float(ci_upper)


def cohens_d(group1: List[float], group2: List[float]) -> float:
    """
    Compute Cohen's d effect size.

    Interpretation:
    - |d| < 0.2: negligible
    - 0.2 <= |d| < 0.5: small
    - 0.5 <= |d| < 0.8: medium
    - |d| >= 0.8: large

    Args:
        group1: First group values
        group2: Second group values

    Returns:
        Cohen's d
    """
    g1, g2 = np.array(group1), np.array(group2)
    n1, n2 = len(g1), len(g2)

    mean1, mean2 = np.mean(g1), np.mean(g2)
    var1, var2 = np.var(g1, ddof=1), np.var(g2, ddof=1)

    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    if pooled_std == 0:
        return 0.0

    return float((mean1 - mean2) / pooled_std)


def hedges_g(group1: List[float], group2: List[float]) -> float:
    """
    Compute Hedges' g effect size (bias-corrected Cohen's d).

    Preferred for small samples (n < 20).
    """
    d = cohens_d(group1, group2)
    n1, n2 = len(group1), len(group2)

    # Correction factor
    correction = 1 - (3 / (4 * (n1 + n2) - 9))
    return d * correction


def interpret_effect_size(d: float) -> str:
    """Interpret Cohen's d or Hedges' g."""
    d = abs(d)
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    else:
        return "large"


def independent_ttest(
    group1: List[float],
    group2: List[float],
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> ComparisonResult:
    """
    Perform independent samples t-test.

    Args:
        group1, group2: Sample values
        alpha: Significance level
        alternative: "two-sided", "less", or "greater"

    Returns:
        ComparisonResult
    """
    t_stat, p_value = stats.ttest_ind(group1, group2, alternative=alternative)
    effect = hedges_g(group1, group2)  # Use Hedges' g for small samples

    return ComparisonResult(
        test_name="Independent t-test",
        statistic=float(t_stat),
        p_value=float(p_value),
        effect_size=effect,
        effect_size_name="Hedges' g",
        significant=p_value < alpha,
        alpha=alpha,
        interpretation=interpret_effect_size(effect),
    )


def paired_ttest(
    before: List[float],
    after: List[float],
    alpha: float = 0.05,
) -> ComparisonResult:
    """
    Perform paired samples t-test.

    For repeated measures (same subjects, before/after).
    """
    t_stat, p_value = stats.ttest_rel(before, after)

    # Effect size for paired: mean difference / std of differences
    diffs = np.array(after) - np.array(before)
    effect = float(np.mean(diffs) / np.std(diffs, ddof=1)) if np.std(diffs) > 0 else 0.0

    return ComparisonResult(
        test_name="Paired t-test",
        statistic=float(t_stat),
        p_value=float(p_value),
        effect_size=effect,
        effect_size_name="Cohen's d (paired)",
        significant=p_value < alpha,
        alpha=alpha,
        interpretation=interpret_effect_size(effect),
    )


def mann_whitney_u(
    group1: List[float],
    group2: List[float],
    alpha: float = 0.05,
) -> ComparisonResult:
    """
    Perform Mann-Whitney U test (non-parametric alternative to t-test).

    Use when normality assumption is violated.
    """
    u_stat, p_value = stats.mannwhitneyu(group1, group2, alternative="two-sided")

    # Effect size: rank-biserial correlation
    n1, n2 = len(group1), len(group2)
    effect = 1 - (2 * u_stat) / (n1 * n2)

    return ComparisonResult(
        test_name="Mann-Whitney U",
        statistic=float(u_stat),
        p_value=float(p_value),
        effect_size=float(effect),
        effect_size_name="rank-biserial r",
        significant=p_value < alpha,
        alpha=alpha,
        interpretation="",  # Different interpretation scale
    )


def wilcoxon_signed_rank(
    before: List[float],
    after: List[float],
    alpha: float = 0.05,
) -> ComparisonResult:
    """
    Perform Wilcoxon signed-rank test (non-parametric paired test).
    """
    stat, p_value = stats.wilcoxon(before, after)

    # Effect size: r = Z / sqrt(N)
    n = len(before)
    z = stats.norm.ppf(1 - p_value / 2)
    effect = z / np.sqrt(n)

    return ComparisonResult(
        test_name="Wilcoxon signed-rank",
        statistic=float(stat),
        p_value=float(p_value),
        effect_size=float(effect),
        effect_size_name="r",
        significant=p_value < alpha,
        alpha=alpha,
    )


def bonferroni_correction(
    p_values: List[float],
    alpha: float = 0.05,
) -> Tuple[List[bool], float]:
    """
    Apply Bonferroni correction for multiple comparisons.

    Most conservative method.

    Args:
        p_values: List of p-values
        alpha: Family-wise error rate

    Returns:
        (significant_flags, corrected_alpha)
    """
    n_tests = len(p_values)
    corrected_alpha = alpha / n_tests
    significant = [p < corrected_alpha for p in p_values]
    return significant, corrected_alpha


def holm_bonferroni_correction(
    p_values: List[float],
    alpha: float = 0.05,
) -> List[bool]:
    """
    Apply Holm-Bonferroni (step-down) correction.

    Less conservative than Bonferroni while controlling FWER.

    Returns:
        List of boolean significance flags
    """
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_indices]

    significant = [False] * n

    for i, (orig_idx, p) in enumerate(zip(sorted_indices, sorted_p)):
        threshold = alpha / (n - i)
        if p >= threshold:
            break
        significant[orig_idx] = True

    return significant


def power_analysis(
    effect_size: float,
    alpha: float = 0.05,
    power: float = 0.80,
    ratio: float = 1.0,
) -> int:
    """
    Compute required sample size for two-group comparison.

    Args:
        effect_size: Expected Cohen's d
        alpha: Significance level
        power: Desired power (1 - beta)
        ratio: n2/n1 ratio

    Returns:
        Required n per group
    """
    from scipy.stats import norm

    z_alpha = norm.ppf(1 - alpha / 2)
    z_beta = norm.ppf(power)

    n = ((z_alpha + z_beta) ** 2 * (1 + 1 / ratio)) / (effect_size ** 2)
    return int(np.ceil(n))


def format_results_table(
    results: Dict[str, List[float]],
    ci_level: float = 0.95,
) -> str:
    """
    Format multiple conditions as a markdown table with statistics.

    Args:
        results: {condition_name: [values]}

    Returns:
        Markdown table string
    """
    lines = ["| Condition | Mean ± Std | 95% CI | N |"]
    lines.append("|-----------|------------|--------|---|")

    for name, values in results.items():
        stat = compute_statistics(values, ci_level)
        lines.append(
            f"| {name} | {stat.mean:.4f} ± {stat.std:.4f} | "
            f"[{stat.ci_lower:.4f}, {stat.ci_upper:.4f}] | {stat.n} |"
        )

    return "\n".join(lines)


def format_comparison_table(
    comparisons: List[Tuple[str, str, ComparisonResult]],
) -> str:
    """
    Format pairwise comparisons as a markdown table.

    Args:
        comparisons: List of (group1_name, group2_name, ComparisonResult)

    Returns:
        Markdown table string
    """
    lines = ["| Comparison | Test | Statistic | p-value | Effect Size | Significant |"]
    lines.append("|------------|------|-----------|---------|-------------|-------------|")

    for g1, g2, result in comparisons:
        sig = "Yes*" if result.significant else "No"
        lines.append(
            f"| {g1} vs {g2} | {result.test_name} | {result.statistic:.4f} | "
            f"{result.p_value:.4f} | {result.effect_size_name}={result.effect_size:.3f} ({result.interpretation}) | {sig} |"
        )

    return "\n".join(lines)


def run_full_analysis(
    conditions: Dict[str, List[float]],
    paired: bool = False,
    alpha: float = 0.05,
) -> Dict:
    """
    Run complete statistical analysis on multiple conditions.

    Args:
        conditions: {condition_name: [values]}
        paired: Whether samples are paired (same subjects)
        alpha: Significance level

    Returns:
        Dictionary with full analysis results
    """
    results = {
        "descriptive": {},
        "comparisons": [],
        "correction": None,
    }

    # Descriptive statistics
    for name, values in conditions.items():
        stat = compute_statistics(values)
        results["descriptive"][name] = stat.to_dict()

    # Pairwise comparisons
    names = list(conditions.keys())
    p_values = []

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            g1, g2 = conditions[names[i]], conditions[names[j]]

            if paired:
                comparison = paired_ttest(g1, g2, alpha=alpha)
            else:
                comparison = independent_ttest(g1, g2, alpha=alpha)

            p_values.append(comparison.p_value)
            results["comparisons"].append({
                "group1": names[i],
                "group2": names[j],
                **comparison.to_dict(),
            })

    # Multiple comparison correction
    if len(p_values) > 1:
        corrected_sig, corrected_alpha = bonferroni_correction(p_values, alpha)
        results["correction"] = {
            "method": "Bonferroni",
            "original_alpha": alpha,
            "corrected_alpha": corrected_alpha,
            "corrected_significant": corrected_sig,
        }

    return results


def save_analysis(results: Dict, filepath: str):
    """Save analysis results to JSON."""
    with open(filepath, "w") as f:
        json.dump(results, f, indent=2, default=str)


# Convenience function for quick reporting
def quick_report(values: List[float], name: str = "Result") -> str:
    """Generate a quick one-line statistical report."""
    stat = compute_statistics(values)
    return f"{name}: {stat}"


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)

    # Generate sample data
    control = np.random.normal(10, 2, 20).tolist()
    treatment = np.random.normal(12, 2, 20).tolist()

    print("=== Statistical Analysis Demo ===\n")

    # Descriptive stats
    print("Control:", quick_report(control, "Control"))
    print("Treatment:", quick_report(treatment, "Treatment"))

    # Comparison
    result = independent_ttest(control, treatment)
    print(f"\n{result}")

    # Power analysis
    required_n = power_analysis(effect_size=0.5)
    print(f"\nRequired n per group for d=0.5: {required_n}")

    # Full analysis
    full = run_full_analysis({"Control": control, "Treatment": treatment})
    print("\nFull analysis saved.")
