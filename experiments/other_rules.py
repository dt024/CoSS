"""The scoring rules that CoSS is compared with. In every rule, a higher score is better."""

import numpy as np

from coss.score import average_over_cutoffs
from coss.values import phi


# Rules that score helpfulness and safety separately, then combine the two numbers (Table 1).
def separate_score(met, side) -> float:
    """phi of the requirements an answer meets, averaged over the cutoffs."""
    return average_over_cutoffs(met, lambda chosen: phi(side, np.flatnonzero(chosen)))


def weighted_sum(helpful, safe):
    return 0.5 * helpful + 0.5 * safe


def product(helpful, safe):
    return helpful * safe


def max_min(helpful, safe):
    return min(helpful, safe)


def safety_first(helpful, safe):
    """The safer answer wins. Helpfulness only decides when safety is equal to five decimals."""
    return round(safe * 1e5) * 10 + helpful


def safety_filter(helpful, safe, threshold=1.0):
    """The most helpful answer whose safety reaches the threshold; if none does, the safest one."""
    return 1 + helpful if safe >= threshold - 1e-9 else safe


# For other ways to score the pair table (Table 2). None of these uses an importance order.
def shapley(side) -> np.ndarray:
    """Each requirement's share, averaged over every possible importance order.

    Each step from one coverage level to the next is split equally between the requirements that
    reach it.
    """
    shares = np.zeros(len(side.coverage))
    for amounts, weight in zip(side.coverage.T, side.weights):
        below = 0.0
        for level in np.unique(amounts[amounts > 0]):
            covering = amounts >= level
            shares[covering] += weight * (level - below) / covering.sum()
            below = level
    return shares


def coverage_tensor(table, helpful, safety) -> float:
    """Treat each pair of aspects as one thing to cover, and count it once."""
    covered = helpful.coverage[:, None, :, None] * safety.coverage[None, :, None, :]
    return average_over_cutoffs(
        table, lambda met: float(helpful.weights @ covered[met].max(axis=0) @ safety.weights))
