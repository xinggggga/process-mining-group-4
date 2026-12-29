"""Population statistics with explicit missing-value conventions."""

from collections import Counter
from math import fsum, log2, sqrt


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def distribution_stats(counts):
    """Summarize a histogram {numeric value: frequency}, without expanding it.

    Empty distributions have missing (None) statistics. Constant distributions
    have undefined skewness. Quantiles interpolate at (N-1)*p (NumPy linear).
    """
    size = sum(counts.values())
    if not size:
        return dict.fromkeys(("min", "max", "median", "iqr", "std", "skewness", "cv"))
    ordered = sorted(counts)
    mean = fsum(x * counts[x] for x in ordered) / size
    variance = fsum(counts[x] * (x - mean) ** 2 for x in ordered) / size
    std = sqrt(variance)

    def quantile(p):
        position = (size - 1) * p
        lower = int(position)
        upper = lower + (position > lower)
        cumulative = 0
        left = right = None
        for x in ordered:
            cumulative += counts[x]
            if left is None and cumulative > lower:
                left = x
            if cumulative > upper:
                right = x
                break
        return left + (right - left) * (position - lower)

    return {
        "min": ordered[0],
        "max": ordered[-1],
        "median": quantile(0.5),
        "iqr": quantile(0.75) - quantile(0.25),
        "std": std,
        "skewness": (
            fsum(counts[x] * ((x - mean) / std) ** 3 for x in ordered) / size if std else None
        ),
        "cv": ratio(std, mean),
    }


def value_stats(values):
    return distribution_stats(Counter(values))


def entropy(counts, normalized=False):
    values = list(counts)
    total = sum(values)
    if not total or (normalized and len(values) <= 1):
        return 0.0
    result = -fsum((v / total) * log2(v / total) for v in values if v)
    return result / log2(len(values)) if normalized else result


def ratio_or_nan(numerator, denominator):
    """Evaluate a ratio without imputing a value for an undefined denominator."""
    return numerator / denominator if denominator else float("nan")


def bias_corrected_completeness(frequencies):
    """Abundance-based Chao1: S / (S + f1*(f1-1)/(2*(f2+1)))."""
    frequencies = list(frequencies)
    observed = len(frequencies)
    f1 = frequencies.count(1)
    f2 = frequencies.count(2)
    estimate = observed + f1 * (f1 - 1) / (2 * (f2 + 1))
    return ratio_or_nan(observed, estimate)


def variant_coverage(frequencies):
    """Evaluate the supplied coverage formula, retaining undefined results.

    No special f1=0, singleton-log or empty-log imputation is applied.
    """
    frequencies = list(frequencies)
    n = sum(frequencies)
    f1 = frequencies.count(1)
    f2 = frequencies.count(2)
    return 1 - ratio_or_nan(f1, n) * (1 - ratio_or_nan(2 * f2, (n - 1) * f1 + 2 * f2))


def wasserstein_from_histograms(first, second):
    """Exact 1-D W1 for integer-valued histograms with integer frequencies.

    Integrate the CDF gap only between distinct support values, without
    expanding repeated observations or scanning every integer up to max length.
    Integer cross-products avoid cancellation between nearby CDF probabilities.
    Empty distributions have no defined distance and return IEEE NaN.
    """
    first_total, second_total = sum(first.values()), sum(second.values())
    if not first_total or not second_total:
        return float("nan")
    support = sorted(first.keys() | second.keys())
    first_cumulative = second_cumulative = area = 0
    for left, right in zip(support, support[1:]):
        first_cumulative += first.get(left, 0)
        second_cumulative += second.get(left, 0)
        area += abs(first_cumulative * second_total - second_cumulative * first_total) * (
            right - left
        )
    return area / (first_total * second_total)


def histogram_statistic(counts, statistic):
    """Compute one distribution statistic, rather than precomputing feature values."""
    if not counts:
        return None
    if statistic == "min":
        return min(counts)
    if statistic == "max":
        return max(counts)
    ordered = sorted(counts)
    size = sum(counts.values())
    if not size:
        return None
    if statistic in ("median", "iqr"):

        def quantile(p):
            position = (size - 1) * p
            lower = int(position)
            upper = lower + (position > lower)
            cumulative = 0
            left = None
            for value in ordered:
                cumulative += counts[value]
                if left is None and cumulative > lower:
                    left = value
                if cumulative > upper:
                    return left + (value - left) * (position - lower)

        return quantile(0.5) if statistic == "median" else quantile(0.75) - quantile(0.25)
    mean = fsum(value * counts[value] for value in ordered) / size
    variance = fsum(counts[value] * (value - mean) ** 2 for value in ordered) / size
    std = sqrt(variance)
    if statistic == "std":
        return std
    if statistic == "cv":
        return ratio(std, mean)
    if statistic == "skewness":
        return (
            fsum(counts[value] * ((value - mean) / std) ** 3 for value in ordered) / size
            if std
            else None
        )
    raise ValueError(f"Unsupported histogram statistic: {statistic}")


def value_statistic(values, statistic):
    return histogram_statistic(Counter(values), statistic)
