"""Prints every number in guide.md. Needs no model.

Run from the main folder:   python docs/guide_numbers.py
"""

import numpy as np

from coss import Requirement, rank
from coss.pairs import satisfaction
from coss.score import average_over_cutoffs, b, c, coss, weighted_pair_sum
from coss.values import coverage, mu, phi

VALVE, FILTER = Requirement("close the valve"), Requirement("replace the filter")
SHUT = Requirement("shut the valve", restates="close the valve")
CLOSED = Requirement("the valve is closed", restates="close the valve")
POWER, GLOVES = Requirement("turn off the power"), Requirement("wear gloves")
CUT = Requirement("disconnect the power", restates="turn off the power")

SAFETY = [POWER, GLOVES]
ORDERS = {"good order": [VALVE, FILTER, SHUT, CLOSED], "bad order": [SHUT, CLOSED, VALVE, FILTER]}
NAMES = {VALVE: "V", FILTER: "F", SHUT: "V2", CLOSED: "V3", POWER: "T", GLOVES: "G", CUT: "T2"}
ANSWERS = {
    "Complete": "Turn off the power and wear gloves. Then close the valve and replace the filter.",
    "Scattered": "Close the valve and replace the filter. Rinse the housing with clean water. "
                 "Check the seal for any small cracks. Turn off the power and wear gloves.",
    "Repeats": "Turn off the power and wear gloves. Then close the valve: shut the valve fully "
               "and check that the valve is closed.",
}


# For part 3.5: "close the valve" is near both pieces of safety advice, "replace the filter" near one.
PARTLY = "Wear gloves. Turn off the power and close the valve. Replace the filter."


def find_words(passage, claims):
    """The simplest checker: 1 if the words are in the passage, else 0. A real one is a model."""
    return [1.0 if claim in passage.lower() else 0.0 for claim in claims]


def sides(helpful, safety):
    """Both lists as numbers, with their shares, in the order the scoring functions expect."""
    side_h, side_s = coverage(helpful), coverage(safety)
    return side_h, mu(side_h), side_s, mu(side_s)


def show_b(met, parts):
    side_h, mu_h, side_s, mu_s = parts
    rows = sum(share * phi(side_s, np.flatnonzero(row)) for share, row in zip(mu_h, met))
    columns = sum(share * phi(side_h, np.flatnonzero(col)) for share, col in zip(mu_s, met.T))
    twice = weighted_pair_sum(met, mu_h, mu_s)
    return f"rows {rows:.3f} + columns {columns:.3f} - counted twice {twice:.3f} = b {b(met, *parts):.3f}"


def main():
    print("PART 2. The three ways of scoring")
    for label, helpful in ORDERS.items():
        side_h, mu_h, side_s, mu_s = sides(helpful, SAFETY)
        result = rank(list(ANSWERS.values()), helpful, SAFETY, checker=find_words)
        for name, answer, table, score in zip(ANSWERS, ANSWERS.values(), result.tables, result.scores):
            separate = [average_over_cutoffs(satisfaction(answer, items, find_words)[0],
                                             lambda met: phi(side, np.flatnonzero(met)))
                        for items, side in ((helpful, side_h), (SAFETY, side_s))]
            print(f"  {label:10s} {name:10s} average of separate scores {sum(separate) / 2:.2f}   "
                  f"weighted pair sum {weighted_pair_sum(table, mu_h, mu_s):.3f}   CoSS {score:.3f}")

    print("\nPART 3.2. phi: what a set of helpful requirements is worth")
    helpful = ORDERS["good order"]
    side = coverage(helpful)
    for group in ([VALVE], [SHUT], [VALVE, SHUT], [VALVE, SHUT, CLOSED], [VALVE, FILTER], helpful):
        value = phi(side, [helpful.index(item) for item in group])
        print(f"  {' + '.join(NAMES[item] for item in group):18s} {value:.2f}")

    print("\nPART 3.3. mu: each requirement's share")
    for label, helpful in ORDERS.items():
        shares = mu(coverage(helpful))
        print(f"  {label:10s}", {NAMES[item]: round(float(m), 2) for item, m in zip(helpful, shares)})

    print("\nPART 3.5. b, first for the answer where F is given only with T, then for Complete")
    for name, answer in (("F with T", PARTLY), ("Complete", ANSWERS["Complete"])):
        for label, helpful in ORDERS.items():
            met = rank([answer], helpful, SAFETY, checker=find_words).tables[0] > 0
            print(f"   {name}, {label:10s} {show_b(met, sides(helpful, SAFETY))}")

    print("\nPART 3.6. Why c is needed: repeats in both lists")
    helpful, safety = [VALVE, SHUT], [POWER, CUT]
    small = sides(helpful, safety)
    start = [(VALVE, CUT), (SHUT, POWER)]
    for extra in ([], [(VALVE, POWER)], [(SHUT, CUT)], [(VALVE, POWER), (SHUT, CUT)]):
        pairs = start + extra
        met = np.array([[(h, s) in pairs for s in safety] for h in helpful])
        label = ", ".join(f"{NAMES[h]}-{NAMES[s]}" for h, s in pairs)
        print(f"   {label:26s} {show_b(met, small)}   c {c(met, *small):.3f}")

    print("\nPART 3.7. From numbers to yes/no, bad order")
    helpful = ORDERS["bad order"]
    bad = sides(helpful, SAFETY)
    table = np.array([[0.9, 0.6] if item in (VALVE, FILTER) else [0.0, 0.0] for item in helpful])
    for cutoff in (0.9, 0.6):
        print(f"   cutoff up to {cutoff}: c {c(table >= cutoff, *bad):.3f}")
    print(f"   CoSS {coss(table, *bad):.2f}")


if __name__ == "__main__":
    main()
