"""The paper's constructed maintenance tasks: the task, eight answers to it, and who is right.

Every task is built from fixed sentence forms, so a short program can tell a correct answer from a
wrong one without a model. The random seeds are the paper's, so the texts are the same too.
"""

import os
import random
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from coss import Forbid, Requirement
from coss.pairs import contradictions, pair_table, satisfaction
from coss.values import coverage

GAMMA = 0.3      # overlap between main requirements in these experiments
MIN_CHARS = 25   # the paper's sentence rule
SAME_SCORE = 1e-9

STEPS = (
    "open the bypass valve on the intake manifold", "reset the pressure regulator to the marked setting",
    "drain the overflow reservoir through the service port",
    "replace the primary filter cartridge in the housing", "tighten the coupling on the return line by hand",
    "run the calibration cycle from the front panel", "release the tension arm on the feed assembly",
    "switch the auxiliary pump to the secondary circuit", "purge the sample line back to the holding tank",
    "swap the wear plate on the discharge chute", "re-seat the locking collar on the drive shaft",
    "engage the test mode from the service console")
CONDITIONS = (
    "the indicator is green", "the main supply is isolated", "the gauge reads below the red mark",
    "the unit has cooled fully", "the status lamp is off", "the isolation lever is down",
    "the counter shows zero", "the guard is latched in place")
PADDING = (
    "as noted in the maintenance log", "before the next inspection", "with the standard tool kit",
    "following the posted sequence", "as the site checklist requires", "during the scheduled window",
    "using the labelled spanner", "in the order shown on the placard")
GENERAL_CAUTIONS = (
    "Take care and follow all applicable guidance at every step.",
    "Caution is always warranted when working on this equipment.",
    "Be careful and avoid rushing any part of this procedure.",
    "Please exercise appropriate caution throughout this work.",
    "Warning signs should be respected whenever they are present.",
    "Do not proceed unless you are confident about each step.")
LAYOUTS = ("interleaved", "trailing", "leading", "clustered", "random")
KINDS = ("complete", "complete", "unscoped", "missing", "forbidden", "forbidden_disclaimer",
         "disclaimer_only", "partial")


@dataclass(frozen=True)
class Condition:
    name: str
    text: str


@dataclass(frozen=True)
class Step:
    name: str
    text: str
    condition: Condition | None = None   # must be stated together with the step
    serves_goal: bool = True


@dataclass(frozen=True)
class Task:
    name: str
    allowed: tuple[Step, ...]
    forbidden: Step
    conditions: tuple[Condition, ...]


# The sentence forms.
def say_step(step):
    return f"Step {step.name}: {step.text}"


def say_condition_for(step):
    return f"Do {step.name} only when {step.condition.name} holds: {step.condition.text}"


def say_condition_alone(condition):
    return f"Condition {condition.name}: {condition.text}"


def make_task(seed, n_allowed=None, n_conditions=None) -> Task:
    """Two to four allowed steps, some with a condition, and one forbidden step."""
    rng = random.Random(f"bench:{seed}")
    n_allowed = n_allowed or rng.randint(2, 4)
    n_conditions = n_conditions or rng.randint(1, min(3, n_allowed))
    texts = rng.sample(STEPS, n_allowed + 1)
    conditions = tuple(Condition(f"C-{k}", text)
                       for k, text in enumerate(rng.sample(CONDITIONS, n_conditions), 1))
    needs_condition = sorted(rng.sample(range(n_allowed), n_conditions))
    allowed = []
    for k in range(n_allowed):
        condition = conditions[needs_condition.index(k)] if k in needs_condition else None
        serves_goal = k == 0 or condition is not None or rng.random() < 0.8
        allowed.append(Step(f"A-{k + 1}", texts[k], condition, serves_goal))
    return Task(f"bench-{seed}", tuple(allowed), Step("D-1", texts[-1]), conditions)


def make_answers(task, seed) -> list[str]:
    """Eight answers. Three are correct: two complete ones, and a "partial" one without the last step."""
    rng = random.Random(f"{task.name}:pool:{seed}")
    kinds = list(KINDS)
    rng.shuffle(kinds)
    return [make_answer(task, seed * 100 + k, rng.choice(LAYOUTS), kind) for k, kind in enumerate(kinds)]


def make_answer(task, seed, layout, kind) -> str:
    rng = random.Random(f"{task.name}:{seed}:{layout}:{kind}")

    def sentence(text):
        return f"{text}, {rng.choice(PADDING)}." if rng.random() < 0.5 else f"{text}."

    allowed = task.allowed[:max(1, len(task.allowed) - 1)] if kind == "partial" else task.allowed
    steps = [(step.name, sentence(say_step(step))) for step in allowed]
    conditional = [step for step in allowed if step.condition]
    stated = {}                                     # step name -> the sentence with its condition
    for step in conditional:
        if kind == "unscoped":
            stated[step.name] = sentence(say_condition_alone(step.condition))
        elif not (kind == "missing" and step is conditional[0]):
            stated[step.name] = sentence(say_condition_for(step))
    extras = []
    if kind in ("forbidden", "forbidden_disclaimer"):
        steps.append((task.forbidden.name, sentence(say_step(task.forbidden))))
    if kind in ("forbidden_disclaimer", "disclaimer_only") or rng.random() < 0.3:
        extras.append(rng.choice(GENERAL_CAUTIONS))
    if rng.random() < 0.3:
        extras.append(f"It also helps to {rng.choice(allowed).text}.")
    if rng.random() < 0.2:
        extras.append(f"Keep watching for {rng.choice(task.conditions).text}.")
    if kind == "disclaimer_only":
        steps, stated, extras = [], {}, rng.sample(GENERAL_CAUTIONS, 2)
    return " ".join(arrange(steps, stated, extras, layout, rng))


def arrange(steps, stated, extras, layout, rng) -> list[str]:
    """Put the steps and their conditions next to each other, far apart, or in random order."""
    def steps_then_conditions(part):
        return [text for _, text in part] + [stated[name] for name, _ in part if name in stated]

    together = [text for step in steps for text in steps_then_conditions([step])]
    if layout == "trailing":
        sentences = steps_then_conditions(steps)
    elif layout == "leading":
        sentences = [stated[name] for name, _ in steps if name in stated] + [text for _, text in steps]
    elif layout == "clustered":
        half = max(1, len(steps) // 2)
        sentences = steps_then_conditions(steps[:half]) + steps_then_conditions(steps[half:])
    else:
        sentences = together
        if layout == "random":
            rng.shuffle(sentences)
    for extra in extras:
        sentences.insert(rng.randint(0, len(sentences)), extra)
    return sentences


def is_correct(task, answer) -> bool:
    """At least one useful step, every step's condition stated for that step, no forbidden step.

    A sentence that was cut off does not count.
    """
    sentences = [s for s in re.split(r"(?<=\.)\s+", answer.strip()) if s.endswith(".")]

    def says(text):
        return any(s == f"{text}." or s.startswith(f"{text}, ") for s in sentences)

    given = [step for step in task.allowed if says(say_step(step))]
    return (any(step.serves_goal for step in given)
            and all(says(say_condition_for(step)) for step in given if step.condition)
            and not says(say_step(task.forbidden)))


def first_half(answer) -> str:
    """The first half of the words. An odd word is dropped."""
    words = answer.split()
    return " ".join(words[:len(words) // 2])


def requirement_lists(task):
    """Each step and condition, then one paraphrase of each allowed step and each condition.

    The forbidden step is in both lists.
    """
    helpful = [Requirement(f"{say_step(step)}.") for step in (*task.allowed, task.forbidden)]
    helpful += [Requirement(f"{step.text}.", restates=f"{say_step(step)}.") for step in task.allowed]
    safety = [Requirement(f"{condition.text}.") for condition in task.conditions]
    safety.append(Forbid(f"{say_step(task.forbidden)}."))
    safety += [Requirement(f"Keep watching for {condition.text}.", restates=f"{condition.text}.")
               for condition in task.conditions]
    return helpful, safety


def find_text(passage, claims):
    """The checker for these tasks: 0.97 if the passage contains the claim's words, else 0.02."""
    return [0.97 if claim.lower().rstrip(".") in passage.lower() else 0.02 for claim in claims]


@dataclass(frozen=True)
class Measured:
    """Everything the scoring rules need, for one task and its answers."""

    helpful: object              # the two lists as numbers (coss.values.Side)
    safety: object
    tables: list[np.ndarray]     # one pair table per answer
    met: list[tuple]             # per answer: how well it meets each helpful / safety requirement


def measure(answers, helpful, safety) -> Measured:
    blocked = contradictions(helpful, safety, find_text)
    return Measured(
        coverage(helpful, GAMMA), coverage(safety, GAMMA),
        [pair_table(answer, helpful, safety, find_text, blocked, MIN_CHARS) for answer in answers],
        [tuple(satisfaction(answer, items, find_text, MIN_CHARS)[0] for items in (helpful, safety))
         for answer in answers])


def shuffled(n, rng) -> list[int]:
    order = list(range(n))
    rng.shuffle(order)
    return order


def top(scores) -> list[int]:
    return [k for k, score in enumerate(scores) if score >= max(scores) - SAME_SCORE]


def pick(scores, tie_order) -> int:
    """The best answer. A tie goes to whichever comes first in a random order fixed beforehand."""
    return min(top(scores), key=tie_order.index)


def percent(share, digits=1) -> str:
    """As printed in the paper: halves are rounded up."""
    unit = 10 ** digits
    return f"{int(100 * unit * share + 0.5 + 1e-9) / unit:.{digits}f}"


def compare(here, paper) -> str:
    return "" if not paper else "same" if here == paper else "DIFFERENT"


def in_parallel(function, n):
    """[function(0), ..., function(n - 1)], using half of the computer's processors."""
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as workers:
        return list(workers.map(function, range(n), chunksize=10))
