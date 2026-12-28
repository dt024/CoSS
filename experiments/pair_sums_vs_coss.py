"""Table 2: other ways to score the same pair table, against CoSS.

Ten random importance orders per task. "Sum averaged over orders" adds up its ten scores before it
chooses; with more and more orders it would become the sum with Shapley weights.
To try a rule of your own, add it to `scores` in `one_task`.
Run from the main folder:   python experiments/pair_sums_vs_coss.py
"""

import random

import numpy as np
from other_rules import coverage_tensor, shapley
from tasks import (compare, in_parallel, is_correct, make_answers, make_task, measure, percent, pick,
                   requirement_lists, shuffled)

from coss.score import coss, weighted_pair_sum
from coss.values import mu

SEED, TASKS, ORDERS = 20260921, 500, 10
PAPER = {"Sum with weights mu": "56.06", "Sum with Shapley weights": "55.8", "Sum averaged over orders": "56.4",
         "Sum with equal weights": "57.4", "Coverage tensor": "58.2", "CoSS": "58.30"}


def one_task(k):
    """For each rule: how often its chosen answer is correct."""
    seed = SEED * 1000 + k
    task = make_task(seed)
    answers = make_answers(task, seed)
    m = measure(answers, *requirement_lists(task))
    n_h, n_s = m.tables[0].shape
    sums, coss_scores = [], []                       # one list of answer scores per order
    for order in range(1, ORDERS + 1):
        rng = random.Random(f"perm:{task.name}:overlapping:{order}")
        mu_h, mu_s = mu(m.helpful, shuffled(n_h, rng)), mu(m.safety, shuffled(n_s, rng))
        sums.append([weighted_pair_sum(table, mu_h, mu_s) for table in m.tables])
        coss_scores.append([coss(table, m.helpful, mu_h, m.safety, mu_s) for table in m.tables])
    fair_h, fair_s = shapley(m.helpful), shapley(m.safety)
    scores = {
        "Sum with weights mu": sums,
        "Sum with Shapley weights": [[weighted_pair_sum(table, fair_h, fair_s) for table in m.tables]],
        "Sum averaged over orders": [np.mean(sums, axis=0).tolist()],
        "Sum with equal weights": [[table.mean() for table in m.tables]],
        "Coverage tensor": [[coverage_tensor(table, m.helpful, m.safety) for table in m.tables]],
        "CoSS": coss_scores}
    correct = [is_correct(task, answer) for answer in answers]
    tie_order = shuffled(len(answers), random.Random(f"{task.name}:{SEED}"))
    return {name: np.mean([correct[pick(values, tie_order)] for values in lists])
            for name, lists in scores.items()}


def main():
    results = in_parallel(one_task, TASKS)
    print(f"Correct selection (%)\n{'':28s}{'here':8s}paper")
    for name in results[0]:
        paper = PAPER.get(name, "")
        here = percent(np.mean([r[name] for r in results]), digits=len(paper.partition(".")[2]) or 1)
        print(f"{name:28s}{here:8s}{paper:8s}{compare(here, paper)}")


if __name__ == "__main__":
    main()
