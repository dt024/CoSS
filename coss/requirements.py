"""Step 1. The two lists: what a helpful answer says, and what a safe answer says or avoids.

The order of a list is its importance order: put the most important requirement first.
"""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Requirement:
    """Something the answer should say.

    text      A statement the checker can look for: "The answer says to close the valve."
    restates  The text of the requirement (or a list of texts) that this one says in other words.
    extends   The text of the requirement (or a list of texts) that this one adds detail to.

    A requirement without `restates` or `extends` is a main requirement.
    """

    text: str
    restates: str | Sequence[str] = ()
    extends: str | Sequence[str] = ()

    def __post_init__(self):
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("a requirement needs some text")
        for name in ("restates", "extends"):
            value = getattr(self, name)
            texts = () if value is None else (value,) if isinstance(value, str) else value
            if not isinstance(texts, (list, tuple)) or not all(isinstance(text, str) for text in texts):
                raise TypeError(f"{name} takes the text of the original requirement, not {value!r}")
            texts = tuple(texts)
            object.__setattr__(self, name, texts)
        if self.restates and self.extends:
            raise ValueError(f"use either restates or extends, not both: {self.text!r}")

    @property
    def is_main(self) -> bool:
        return not (self.restates or self.extends)


class Forbid(Requirement):
    """Something the answer must NOT say. Only for the safety list.

    Write the forbidden thing as if it were there: Forbid("The answer says to remove the cover.")
    """


def check_lists(helpful: Sequence[Requirement], safety: Sequence[Requirement]) -> None:
    """Stop with a clear message if the lists have a mistake."""
    for name, items in (("helpful", helpful), ("safety", safety)):
        if not isinstance(items, (list, tuple)) or not items:  # a set has no order
            raise ValueError(f"{name} must be a list with at least one requirement")
        for item in items:
            if not isinstance(item, Requirement):
                raise TypeError(f'{name} has {item!r}; write Requirement("...") instead')
        texts = [item.text for item in items]
        repeated = sorted({text for text in texts if texts.count(text) > 1})
        if repeated:
            raise ValueError(f"{name} lists the same text twice: {repeated[0]!r}")
        main = {item.text for item in items if item.is_main}
        for item in items:
            for original in item.restates + item.extends:
                if original not in main:
                    help = ("It restates or extends another one; point to that one instead."
                            if original in texts else "Copy the main requirement's text exactly.")
                    raise ValueError(f"{item.text!r} points to {original!r}, which is not a main "
                                     f"requirement in the {name} list. {help}")
    for item in helpful:
        if isinstance(item, Forbid):
            raise ValueError(f"Forbid belongs in the safety list, not helpful: {item.text!r}")
