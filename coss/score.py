"""Step 4. Turn a pair table into one score. (Paper, Section 3.5.)

`chosen` is a table of True and False: the pairs that count as met.
In every function, rows are helpful requirements and columns are safety requirements.
"""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_array

from .values import Side, phi


def weighted_pair_sum(table, mu_h, mu_s) -> float:
    """The simple alternative: add up all pairs, each weighted by its two shares."""
    return float(mu_h @ np.asarray(table, dtype=float) @ mu_s)


def b(chosen, helpful: Side, mu_h, safety: Side, mu_s) -> float:
    """Value the pairs row by row, then column by column, and remove what was counted twice."""
    chosen = np.asarray(chosen, dtype=bool)
    rows = sum(share * phi(safety, np.flatnonzero(row)) for share, row in zip(mu_h, chosen))
    columns = sum(share * phi(helpful, np.flatnonzero(col)) for share, col in zip(mu_s, chosen.T))
    return float(rows + columns - weighted_pair_sum(chosen, mu_h, mu_s))


def c(chosen, helpful: Side, mu_h, safety: Side, mu_s) -> float:
    """The lowest b over the chosen pairs and every larger set, so an extra pair never lowers a score.

    There can be millions of larger sets, so a solver finds the best one. Each pair gets a variable:
    0 is out, 1 is in. phi needs the highest coverage among the chosen pairs. That is split into
    levels, and each level gets a variable that must be 1 if any pair reaching that level is in.
    In a problem of this form there is always a best answer made of whole 0s and 1s (it is a minimum
    cut), and the simplex method used here ("highs-ds") returns such an answer.
    """
    chosen = np.asarray(chosen, dtype=bool)
    pair = np.arange(chosen.size).reshape(chosen.shape)  # the variable number of each pair
    cost = list(-np.outer(mu_h, mu_s).ravel())           # b subtracts the pairs counted twice
    limits = []                                          # (pair, level): the pair needs that level

    def add_levels(pairs, amounts, worth):
        below = 0.0
        for level in np.unique(amounts[amounts > 0]):
            limits.extend((p, len(cost)) for p in pairs[amounts >= level])
            cost.append(worth * (level - below))
            below = level

    for i, share in enumerate(mu_h):
        for amounts, weight in zip(safety.coverage.T, safety.weights):
            add_levels(pair[i], amounts, share * weight)
    for j, share in enumerate(mu_s):
        for amounts, weight in zip(helpful.coverage.T, helpful.weights):
            add_levels(pair[:, j], amounts, share * weight)

    pairs, levels = np.array(limits).T
    line, ones = np.arange(len(limits)), np.ones(len(limits))
    matrix = csr_array((np.append(ones, -ones), (np.append(line, line), np.append(pairs, levels))),
                       shape=(len(limits), len(cost)))   # each line says: pair - level <= 0
    lowest = np.zeros(len(cost))
    lowest[:chosen.size] = chosen.ravel()                # pairs already chosen must stay in
    answer = linprog(cost, A_ub=matrix, b_ub=np.zeros(len(limits)),
                     bounds=np.column_stack([lowest, np.ones(len(cost))]), method="highs-ds",
                     options={"dual_feasibility_tolerance": 1e-10, "primal_feasibility_tolerance": 1e-10})
    if not answer.success:
        raise RuntimeError(f"the solver did not find c: {answer.message}")
    best_set = answer.x[:chosen.size].reshape(chosen.shape) > 0.5
    return b(best_set, helpful, mu_h, safety, mu_s)


def average_over_cutoffs(scores, value) -> float:
    """The average of value(met) over every cutoff from 0 to 1.

    `met` marks the entries that score at least the cutoff. It only changes at the scores
    themselves, so those are the only cutoffs to try. When nothing is met, the value must be 0.
    (The paper calls this the Lovasz extension.)
    """
    scores = np.asarray(scores, dtype=float)
    cutoffs = np.unique(scores[scores > 0])[::-1]        # highest first
    widths = cutoffs - np.append(cutoffs[1:], 0.0)
    return float(sum(width * value(scores >= cutoff) for cutoff, width in zip(cutoffs, widths)))


def coss(table, helpful: Side, mu_h, safety: Side, mu_s) -> float:
    """The CoSS score of a pair table: c averaged over the cutoffs."""
    return average_over_cutoffs(table, lambda met: c(met, helpful, mu_h, safety, mu_s))
