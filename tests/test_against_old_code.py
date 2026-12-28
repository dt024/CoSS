"""The new code must give the same numbers as the original research code (saved in reference.json)."""

import json
from pathlib import Path

import numpy as np
import pytest

from coss import Forbid, Requirement
from coss.pairs import contradictions, pair_table, satisfaction
from coss.score import b, c, coss
from coss.values import coverage, mu, phi

REFERENCE = json.loads((Path(__file__).parent / "reference.json").read_text())


def build(items):
    def make(item):
        kind = Forbid if item["kind"] == "forbid" else Requirement
        return kind(item["text"], restates=[items[k]["text"] for k in item["restates"]],
                    extends=[items[k]["text"] for k in item["extends"]])
    return [make(item) for item in items]


def word_share_checker(passage, claims):
    """The simple checker used to save the reference: the share of a claim's words in the passage."""
    words = set(passage.lower().replace(".", " ").replace("!", " ").replace("?", " ").split())
    return [sum(word in words for word in claim.lower().split()) / len(claim.split()) for claim in claims]


@pytest.mark.parametrize("case", REFERENCE["scores"])
def test_values_and_scores(case):
    helpful = coverage(build(case["helpful"]), case["gamma"])
    safety = coverage(build(case["safety"]), case["gamma"])
    mu_h, mu_s = mu(helpful, case["order_h"]), mu(safety, case["order_s"])
    table = np.array(case["table"])
    sides = (helpful, mu_h, safety, mu_s)
    assert phi(helpful, case["subset_h"]) == pytest.approx(case["phi_h"], abs=1e-9)
    assert mu_h == pytest.approx(case["mu_h"], abs=1e-9)
    assert mu_s == pytest.approx(case["mu_s"], abs=1e-9)
    assert b(table >= case["cutoff"], *sides) == pytest.approx(case["b"], abs=1e-9)
    assert c(table >= case["cutoff"], *sides) == pytest.approx(case["c"], abs=1e-9)
    assert coss(table, *sides) == pytest.approx(case["score"], abs=1e-9)


@pytest.mark.parametrize("case", REFERENCE["tables"])
def test_pair_tables(case):
    helpful, safety = build(case["helpful"]), build(case["safety"])
    blocked = contradictions(helpful, safety, word_share_checker)
    alone, _ = satisfaction(case["answer"], helpful + safety, word_share_checker, min_chars=25)
    table = pair_table(case["answer"], helpful, safety, word_share_checker, blocked, min_chars=25)
    assert np.argwhere(blocked).tolist() == case["blocked"]
    assert alone == pytest.approx(case["helpful_alone"] + case["safety_alone"], abs=1e-9)
    assert table == pytest.approx(np.array(case["table"]), abs=1e-9)
