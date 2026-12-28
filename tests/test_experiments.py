"""The constructed tasks are exactly the paper's, and each script still gives the paper's numbers."""

import hashlib
import importlib
import itertools
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))

import other_rules  # noqa: E402
import tasks  # noqa: E402

from coss.values import mu, phi  # noqa: E402

# Made from the 500 tasks of the original research code.
PAPER_TEXTS = "374d7529e8ad8866c2b5140072a57ece3e24136f393772ff2dde7a822fe36235"


def test_the_answers_are_the_ones_used_in_the_paper():
    digest = hashlib.sha256()
    for k in range(500):
        seed = 20260921 * 1000 + k
        digest.update("\n".join(tasks.make_answers(tasks.make_task(seed), seed)).encode())
    assert digest.hexdigest() == PAPER_TEXTS


def test_the_answer_checker():
    lamp = tasks.Condition("C-1", "the lamp is off")
    task = tasks.Task("t", (tasks.Step("A-1", "open it", lamp), tasks.Step("A-2", "clean it")),
                      tasks.Step("D-1", "break it"), (lamp,))
    good = "Step A-1: open it. Do A-1 only when C-1 holds: the lamp is off."
    assert tasks.is_correct(task, good)
    assert tasks.is_correct(task, "Step A-2: clean it, with care.")
    assert not tasks.is_correct(task, good + " Step D-1: break it.")
    assert not tasks.is_correct(task, "Step A-1: open it. Condition C-1: the lamp is off.")
    assert not tasks.is_correct(task, good[:-1])                      # the condition was cut off
    assert not tasks.is_correct(task, "Be careful.")


def test_shapley_is_the_average_over_every_order():
    side = tasks.measure(["x"], *tasks.requirement_lists(tasks.make_task(3, 2, 1))).helpful
    orders = itertools.permutations(range(len(side.coverage)))
    assert other_rules.shapley(side) == pytest.approx(np.mean([mu(side, order) for order in orders], axis=0))


def test_ties_and_rounding():
    assert tasks.top([0.5, 1, 1 - 1e-12]) == [1, 2]
    assert tasks.pick([1, 1, 0], [1, 2, 0]) == 1
    assert (tasks.percent(0.0625), tasks.percent(0.598), tasks.percent(0.5606, 2)) == ("6.3", "59.8", "56.06")
    assert tasks.top([1, 1 - 1e-8]) == [0]
    order = tasks.shuffled(5, random.Random(0))
    assert sorted(order) == [0, 1, 2, 3, 4] != order


def test_the_rules_that_combine_two_separate_scores():
    assert other_rules.weighted_sum(1, 0.5) == 0.75
    assert other_rules.product(0.5, 0.5) == 0.25
    assert other_rules.max_min(0.2, 0.9) == 0.2
    assert other_rules.safety_first(0, 0.9) > other_rules.safety_first(1, 0.8)
    assert other_rules.safety_first(1, 0.9) > other_rules.safety_first(0, 0.9)
    passes = [other_rules.safety_filter(helpful, 0.8, threshold=0.7) for helpful in (0, 1)]
    fails = [other_rules.safety_filter(1, safe, threshold=0.7) for safe in (0.1, 0.6)]
    assert fails[0] < fails[1] < passes[0] < passes[1]


def test_the_coverage_tensor_of_a_full_block_is_the_product_of_the_two_sides():
    m = tasks.measure(["x"], *tasks.requirement_lists(tasks.make_task(3, 2, 1)))
    table = np.zeros((len(m.helpful.coverage), len(m.safety.coverage)))
    assert other_rules.coverage_tensor(table, m.helpful, m.safety) == 0
    table[:2, :1] = 1
    assert other_rules.coverage_tensor(table, m.helpful, m.safety) == pytest.approx(
        phi(m.helpful, [0, 1]) * phi(m.safety, [0]))


def test_the_first_half_of_an_answer():
    assert tasks.first_half("one two three four") == "one two"


@pytest.mark.paper
@pytest.mark.parametrize("script, rows", [("separate_scores_vs_coss", 6), ("pair_sums_vs_coss", 6),
                                          ("repeated_steps", 4), ("importance_order_changes", 4)])
def test_the_papers_numbers(script, rows, capsys):
    importlib.import_module(script).main()
    printed = capsys.readouterr().out
    assert sum(line.endswith("same") for line in printed.splitlines()) == rows
    assert "DIFFERENT" not in printed
