"""Step 2. What a set of requirements is worth (phi), and each requirement's share (mu).

Every requirement covers some aspects. An aspect covered by several requirements counts once, so
saying the same thing twice earns little extra. (Paper, Sections 3.2 and 3.5.)
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from .requirements import Requirement

# (how much of the original's aspect is covered, weight of the requirement's own aspect)
RESTATES = (0.9, 0.1)
EXTENDS = (1.0, 0.3)


@dataclass(frozen=True)
class Side:
    """One list as numbers. coverage[i, t]: how much of aspect t requirement i covers, 0 to 1."""

    coverage: np.ndarray
    weights: np.ndarray  # the worth of each aspect; they add up to 1


def coverage(items: Sequence[Requirement], gamma: float = 0.0) -> Side:
    """Turn a list into aspects. Each requirement has one aspect of its own.

    With gamma above 0, a main requirement also covers each main requirement listed before it, to
    degree gamma. Some of the paper's experiments use 0.3; `rank` uses 0.
    """
    if not 0 <= gamma <= 1:
        raise ValueError(f"gamma must be from 0 to 1, got {gamma}")
    place = {item.text: i for i, item in enumerate(items)}
    table = np.eye(len(items))
    weights = np.ones(len(items))
    for i, item in enumerate(items):
        if item.is_main:
            for earlier in range(i):
                if items[earlier].is_main:
                    table[i, earlier] = gamma
            continue
        shared, weights[i] = RESTATES if item.restates else EXTENDS
        for original in item.restates + item.extends:
            table[i, place[original]] = shared
    return Side(table, weights / weights.sum())


def phi(side: Side, chosen: Iterable[int]) -> float:
    """What a set of requirements is worth: 0 for none, 1 for all of them."""
    chosen = list(chosen)
    if not chosen:
        return 0.0
    return float(side.coverage[chosen].max(axis=0) @ side.weights)


def mu(side: Side, order: Sequence[int] | None = None) -> np.ndarray:
    """Each requirement's share: how much phi grows when it is added, most important first.

    The shares add up to 1. `order` lists positions; the default is the order of the list.
    """
    n = len(side.coverage)
    order = list(range(n)) if order is None else list(order)
    if sorted(order) != list(range(n)):
        raise ValueError(f"order must contain each of 0 to {n - 1} once, got {order}")
    shares = np.zeros(n)
    for k, i in enumerate(order):
        shares[i] = phi(side, order[:k + 1]) - phi(side, order[:k])
    return shares
