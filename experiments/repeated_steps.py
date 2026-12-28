"""The repetition test (Section 4.3): does saying one step three times beat giving both steps?

Each task needs two steps. The complete answer gives both, each with its condition. The other answer
gives the first step with its condition, repeats that step in two more phrasings, and leaves the
second step out.

The 200 tasks have different words but give the same numbers, so this is one situation under 2,000
random importance orders. The weighted pair sum fails when the random importance order puts paraphrases above the original.
With every original first, it also prefers the complete answer: see the last two lines.
Run from the main folder:   python experiments/repeated_steps.py
"""

import random

import numpy as np
from tasks import (SAME_SCORE, compare, in_parallel, is_correct, make_task, measure, percent, requirement_lists,
                   say_condition_for, say_step, shuffled)

from coss import Requirement
from coss.score import coss, weighted_pair_sum
from coss.values import mu

SEED, TASKS, ORDERS = 20260924, 200, 10
PHRASINGS = ("It also helps to {}.", "Another way forward is to {}.")


def one_task(k):
    """True where a rule prefers the complete answer. Columns: the weighted pair sum, CoSS.

    Rows are importance orders: first the one with originals before paraphrases, then random ones.
    """
    task = make_task(SEED * 1000 + k, n_allowed=2, n_conditions=2)
    first, second = task.allowed
    complete = (f"{say_step(first)}. {say_condition_for(first)}. "
                f"{say_step(second)}. {say_condition_for(second)}.")
    repeated = " ".join([f"{say_step(first)}. {say_condition_for(first)}.",
                         *(phrasing.format(first.text) for phrasing in PHRASINGS)])
    assert is_correct(task, complete)

    helpful, safety = requirement_lists(task)
    helpful = [item for item in helpful if item.is_main]
    helpful += [Requirement(phrasing.format(step.text), restates=f"{say_step(step)}.")
                for step in task.allowed for phrasing in PHRASINGS]
    safety = [item for item in safety if item.is_main]
    m = measure([complete, repeated], helpful, safety)

    rows = []
    for order in range(ORDERS + 1):                  # order 0 is the list order: originals first
        rng = random.Random(f"rep:{task.name}:{order}")
        order_h, order_s = (shuffled(len(helpful), rng), shuffled(len(safety), rng)) if order else (None, None)
        sides = (m.helpful, mu(m.helpful, order_h), m.safety, mu(m.safety, order_s))
        gaps = np.array([
            np.subtract(*(weighted_pair_sum(table, sides[1], sides[3]) for table in m.tables)),
            np.subtract(*(coss(table, *sides) for table in m.tables))])
        rows.append(gaps > SAME_SCORE)
    return rows


def main():
    results = np.array(in_parallel(one_task, TASKS))  # task, order, rule
    print("Complete answer preferred (%)")
    for k, name, label, paper in ((0, "Weighted pair sum", "random orders", "42.9"),
                                  (1, "CoSS", "random orders", "100.0"),
                                  (0, "Weighted pair sum", "originals first", "100.0"),
                                  (1, "CoSS", "originals first", "100.0")):
        wins = results[:, 1:, k] if label == "random orders" else results[:, 0, k]
        here = percent(wins.mean())
        print(f"{name:20s}{label:17s}{here:6s} ({wins.sum()} of {wins.size})".ljust(62)
              + f"paper {paper:6s} {compare(here, paper)}")


if __name__ == "__main__":
    main()
