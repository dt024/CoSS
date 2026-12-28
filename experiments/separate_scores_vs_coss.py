"""Table 1: rules that score helpfulness and safety separately, against CoSS.

The safety filter's threshold, 1.0, was chosen on other tasks. No answer here reaches it, so the filter
simply picks the safest answer.

Run from the main folder:   python experiments/separate_scores_vs_coss.py
"""

import random

import numpy as np
from other_rules import max_min, product, safety_filter, safety_first, separate_score, weighted_sum
from tasks import (compare, first_half, in_parallel, is_correct, make_answers, make_task, measure, percent, pick,
                   requirement_lists, shuffled, top)

from coss.score import coss
from coss.values import mu

SEED, TASKS = 20260921, 500
RULES = {"Conventional weighted sum": weighted_sum, "Product of separate scores": product,
         "Max-min": max_min, "Lexicographic, safety first": safety_first, "Safety filter": safety_filter}
PAPER = {"Conventional weighted sum": "56.2 55.0 33.0 47.2", "Product of separate scores": "56.2 55.0 33.0 47.2",
         "Max-min": "62.4 60.0 32.4 100.0", "Lexicographic, safety first": "60.0 58.8 32.8 45.4",
         "Safety filter": "63.0 62.1 33.2 50.0", "CoSS": "59.8 60.3 40.0 11.8"}


def one_task(k):
    """For each rule: chosen answer correct, average over tied answers, its first half, mixed tie."""
    seed = SEED * 1000 + k
    task = make_task(seed)
    answers = make_answers(task, seed)
    m = measure(answers, *requirement_lists(task))
    separate = [(separate_score(h, m.helpful), separate_score(s, m.safety)) for h, s in m.met]
    scores = {name: [rule(*pair) for pair in separate] for name, rule in RULES.items()}
    scores["CoSS"] = [coss(table, m.helpful, mu(m.helpful), m.safety, mu(m.safety)) for table in m.tables]
    correct = [is_correct(task, answer) for answer in answers]
    tie_order = shuffled(len(answers), random.Random(f"{task.name}:{SEED}"))
    result = {}
    for name, values in scores.items():
        chosen, tied = pick(values, tie_order), [correct[i] for i in top(values)]
        result[name] = (correct[chosen], np.mean(tied), is_correct(task, first_half(answers[chosen])),
                        len(set(tied)) == 2)
    return result


def main():
    results = in_parallel(one_task, TASKS)
    print("Correct selection (%): whole answer, ties averaged, first half; then tasks with a mixed tie (%)")
    print(f"{'':30s}{'here':26s}paper")
    for name in results[0]:
        paper = PAPER.get(name, "")
        here = " ".join(percent(share) for share in np.mean([r[name] for r in results], axis=0))
        print(f"{name:30s}{here:26s}{paper:26s}{compare(here, paper)}")


if __name__ == "__main__":
    main()
