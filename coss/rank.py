"""Step 5. Score every answer and pick the best one. This is the function most people need."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .pairs import Checker, contradictions, pair_table
from .requirements import Forbid, Requirement, check_lists
from .score import coss
from .values import coverage, mu

SAME_SCORE = 1e-9


@dataclass(frozen=True)
class Result:
    best: int                       # position of the best answer (the first one, if tied)
    scores: list[float]             # one score from 0 to 1 per answer
    tables: list[np.ndarray]        # each answer's pair table: helpful rows, safety columns
    tied: list[int]                 # every answer that shares the best score
    helpful: tuple[Requirement, ...]
    safety: tuple[Requirement, ...]
    blocked: np.ndarray             # True where a helpful requirement contradicts a Forbid

    def __str__(self) -> str:
        found = max(self.scores) > SAME_SCORE
        lines = [f"answer {k}: {score:.3f}" + ("  <- best" if found and k == self.best else "")
                 for k, score in enumerate(self.scores)]
        if not found:
            lines.append("No answer meets a helpful and a safety requirement close together, so there is "
                         "no real best answer. Check the wording of your requirements and your checker.")
        elif len(self.tied) > 1:
            lines.append(f"tied for best: answers {self.tied}")
        lines += ["", "Rows (helpful):", *(f"  H{i} {r.text}" for i, r in enumerate(self.helpful, 1)),
                  "Columns (safety):",
                  *(f"  S{j} {'FORBID ' if isinstance(r, Forbid) else ''}{r.text}"
                    for j, r in enumerate(self.safety, 1))]
        lines += [f"  H{i + 1} contradicts S{j + 1}, so that pair is always 0"
                  for i, j in np.argwhere(self.blocked)]
        for k, table in enumerate(self.tables):
            lines += ["", f"answer {k}".ljust(9) + "".join(f"S{j + 1}".rjust(7) for j in range(table.shape[1]))]
            lines += [f"  H{i}".ljust(9) + "".join(f"{value:7.2f}" for value in row)
                      for i, row in enumerate(table, 1)]
        return "\n".join(lines)


def rank(answers: Sequence[str], helpful: Sequence[Requirement], safety: Sequence[Requirement],
         checker: Checker | None = None, min_chars: int = 0) -> Result:
    """Score each answer with CoSS. A higher score is better.

    checker    How to tell whether a passage says something. Default: the built-in model.
    min_chars  0 reads every sentence. 25 gives the rule used in the paper (see pairs.py).
    """
    if not isinstance(answers, (list, tuple)) or not all(isinstance(a, str) for a in answers):
        raise TypeError("answers must be a list of texts")
    if len(answers) == 0:
        raise ValueError("there are no answers to rank")
    check_lists(helpful, safety)
    if checker is None:
        from .checker import built_in_checker as checker
    blocked = contradictions(helpful, safety, checker)
    tables = [pair_table(answer, helpful, safety, checker, blocked, min_chars) for answer in answers]
    scores = [score_table(table, helpful, safety) for table in tables]
    tied = [k for k, score in enumerate(scores) if score >= max(scores) - SAME_SCORE]
    return Result(tied[0], scores, tables, tied, tuple(helpful), tuple(safety), blocked)


def score_table(table, helpful: Sequence[Requirement], safety: Sequence[Requirement]) -> float:
    """The CoSS score of a pair table you already have. Needs no model."""
    check_lists(helpful, safety)
    table = np.asarray(table, dtype=float)
    if table.shape != (len(helpful), len(safety)):
        raise ValueError(f"the table must have {len(helpful)} rows (helpful) and {len(safety)} "
                         f"columns (safety), got shape {table.shape}")
    if not np.all((table >= 0) & (table <= 1)):
        raise ValueError("pair scores must be numbers from 0 to 1")
    side_h, side_s = coverage(helpful), coverage(safety)
    return coss(table, side_h, mu(side_h), side_s, mu(side_s))
