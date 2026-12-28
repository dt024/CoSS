"""Facts about the method that must always hold, checked without the old code."""

import itertools

import numpy as np
import pytest

from coss import Requirement, score_table
from coss.score import b, c, coss, weighted_pair_sum
from coss.values import Side, coverage, mu, phi

VALVE, FILTER = Requirement("close the valve"), Requirement("replace the filter")
SHUT = Requirement("shut the valve", restates="close the valve")
TWICE = Requirement("close the valve two full turns", extends="close the valve")
POWER, GLOVES = Requirement("turn off the power"), Requirement("wear gloves")
CUT = Requirement("disconnect the power", restates="turn off the power")


def sides(helpful, safety, gamma=0.0, order_h=None, order_s=None):
    side_h, side_s = coverage(helpful, gamma), coverage(safety, gamma)
    return side_h, mu(side_h, order_h), side_s, mu(side_s, order_s)


def every_larger_set(chosen):
    free = np.argwhere(~chosen)
    for picks in itertools.product([False, True], repeat=len(free)):
        larger = chosen.copy()
        for (i, j), pick in zip(free, picks):
            larger[i, j] = pick
        yield larger


@pytest.mark.parametrize("seed", range(40))
def test_c_is_the_lowest_b_over_every_larger_set(seed):
    rng = np.random.default_rng(seed)
    parts = sides([VALVE, FILTER, SHUT, TWICE][: rng.integers(2, 5)], [POWER, CUT, GLOVES],
                  gamma=rng.choice([0, 0.3]), order_s=rng.permutation(3).tolist())
    chosen = rng.random((len(parts[1]), 3)) < 0.4
    assert c(chosen, *parts) == pytest.approx(min(b(s, *parts) for s in every_larger_set(chosen)), abs=1e-9)


@pytest.mark.parametrize("small", [1e-2, 3e-4, 1e-5])
def test_c_is_exact_when_some_requirements_are_worth_almost_nothing(small):
    side = Side(np.array([[1, 0, 0], [0.9, 1, 0], [0, 0, 1]]), np.array([small, small / 10, 1 - 1.1 * small]))
    parts = side, mu(side), side, mu(side)
    chosen = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=bool)
    lowest = min(b(s, *parts) for s in every_larger_set(chosen))
    assert c(chosen, *parts) == pytest.approx(lowest, rel=1e-6, abs=0)


def test_an_answer_with_only_the_paraphrase_keeps_its_credit():
    parts = sides([VALVE, FILTER, SHUT], [POWER, GLOVES])
    original, paraphrase = np.array([[1, 1], [1, 1], [0, 0]]), np.array([[0, 0], [1, 1], [1, 1]])
    assert coss(paraphrase, *parts) == pytest.approx(coss(original, *parts))
    assert weighted_pair_sum(paraphrase, parts[1], parts[3]) < 0.6 * coss(paraphrase, *parts)


def test_gamma_must_be_a_share():
    with pytest.raises(ValueError, match="from 0 to 1"):
        coverage([VALVE, FILTER], gamma=1.5)


def test_an_extra_pair_can_lower_b_but_never_c():
    parts = sides([VALVE, SHUT], [POWER, CUT])
    crossed = np.array([[False, True], [True, False]])
    more = np.array([[True, True], [True, False]])
    assert b(more, *parts) < b(crossed, *parts)
    assert c(more, *parts) >= c(crossed, *parts) - 1e-12


def test_a_complete_block_keeps_the_original_value():
    helpful, mu_h, safety, mu_s = parts = sides([VALVE, FILTER, SHUT, TWICE], [POWER, CUT, GLOVES], 0.3)
    for size in range(5):
        for rows in itertools.combinations(range(4), size):
            chosen = np.zeros((4, 3), dtype=bool)
            chosen[list(rows)] = True
            assert c(chosen, *parts) == pytest.approx(phi(helpful, rows), abs=1e-9)
    for size in range(4):
        for columns in itertools.combinations(range(3), size):
            chosen = np.zeros((4, 3), dtype=bool)
            chosen[:, list(columns)] = True
            assert c(chosen, *parts) == pytest.approx(phi(safety, columns), abs=1e-9)


@pytest.mark.parametrize("seed", range(20))
def test_the_more_pairs_there_are_the_less_a_new_one_adds_to_c(seed):
    rng = np.random.default_rng(seed)
    parts = sides([VALVE, FILTER, SHUT, TWICE], [POWER, CUT, GLOVES], 0.3, rng.permutation(4).tolist())
    few = rng.random((4, 3)) < 0.3
    many = few | (rng.random((4, 3)) < 0.4)
    for new in np.argwhere(~many):
        one = np.zeros((4, 3), dtype=bool)
        one[tuple(new)] = True
        gain_few = c(few | one, *parts) - c(few, *parts)
        gain_many = c(many | one, *parts) - c(many, *parts)
        assert gain_many <= gain_few + 1e-9


def test_without_overlap_coss_is_the_weighted_pair_sum():
    helpful, mu_h, safety, mu_s = parts = sides([VALVE, FILTER], [POWER, GLOVES])
    table = np.random.default_rng(0).random((2, 2))
    assert coss(table, *parts) == pytest.approx(weighted_pair_sum(table, mu_h, mu_s), abs=1e-9)


def test_the_importance_order_moves_the_shares_but_not_the_values():
    side = coverage([VALVE, SHUT])
    assert mu(side, [0, 1]) == pytest.approx([1 / 1.1, 0.1 / 1.1])
    assert mu(side, [1, 0]) == pytest.approx([0.1 / 1.1, 1 / 1.1])
    assert phi(side, [0, 1]) == pytest.approx(1)
    with pytest.raises(ValueError, match="order must contain"):
        mu(side, [0, 0])


def test_all_pairs_score_1_and_no_pairs_score_0():
    assert score_table(np.ones((3, 2)), [VALVE, FILTER, SHUT], [POWER, GLOVES]) == pytest.approx(1)
    assert score_table(np.zeros((3, 2)), [VALVE, FILTER, SHUT], [POWER, GLOVES]) == 0


def test_the_water_filter_example_from_the_guide():
    third = Requirement("the valve is closed", restates="close the valve")
    parts = sides([VALVE, FILTER, SHUT, third], [POWER, GLOVES], order_h=[2, 3, 0, 1])
    table = np.array([[0.9, 0.6], [0.9, 0.6], [0, 0], [0, 0]])
    assert coss(table, *parts) == pytest.approx(0.6818, abs=1e-4)
    assert weighted_pair_sum(table, parts[1], parts[3]) == pytest.approx(0.375, abs=1e-4)
