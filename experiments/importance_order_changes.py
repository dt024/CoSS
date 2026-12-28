"""Table 3: how often the chosen answer changes when only the importance order changes.

This uses real model answers, so it starts from saved numbers instead of texts. Each pool in
data/importance_order_pools.json has:
    generator          which model wrote the eight answers
    helpful, safety    each requirement's kind, and the positions of the requirements it repeats
    orders             nine orders estimated by a language model, and nine random ones
    tie_order          the random order that settles ties
    tables             one pair table per answer
Run from the main folder:   python experiments/importance_order_changes.py
"""

import json
from functools import lru_cache
from pathlib import Path

from tasks import compare, in_parallel, percent, pick

from coss import Requirement
from coss.score import coss, weighted_pair_sum
from coss.values import coverage, mu

DATA = Path(__file__).parent / "data" / "importance_order_pools.json"
PAPER = (("estimated", "Qwen3-8B", "10.0 3.1"), ("estimated", "Llama-3.1-8B-Instruct", "6.3 1.9"),
         ("estimated", "both", "8.1 2.5"), ("random", "both", "13.4 4.1"))


def build(items):
    """Requirements with placeholder texts: only how they overlap matters here."""
    return [Requirement(str(k), **({kind: [str(p) for p in originals]} if originals else {}))
            for k, (kind, originals) in enumerate(items)]


@lru_cache(maxsize=1)
def load_pools():
    return json.loads(DATA.read_text())["pools"]


def changes(pool, source):
    """Does the choice change over the nine orders? One answer for each of the two rules."""
    helpful, safety = coverage(build(pool["helpful"])), coverage(build(pool["safety"]))
    chosen_by_sum, chosen_by_coss = set(), set()
    for order_h, order_s in pool["orders"][source]:
        mu_h, mu_s = mu(helpful, order_h), mu(safety, order_s)
        chosen_by_sum.add(pick([weighted_pair_sum(t, mu_h, mu_s) for t in pool["tables"]], pool["tie_order"]))
        chosen_by_coss.add(pick([coss(t, helpful, mu_h, safety, mu_s) for t in pool["tables"]],
                                pool["tie_order"]))
    return len(chosen_by_sum) > 1, len(chosen_by_coss) > 1


def one_pool(k):
    return {source: changes(load_pools()[k], source) for source in ("estimated", "random")}


def main():
    pools = load_pools()
    changed = in_parallel(one_pool, len(pools))
    print("Pools where the chosen answer changes (%): weighted pair sum, CoSS")
    print(f"{'':40s}{'here':12s}paper")
    for source, generator, paper in PAPER:
        rows = [row[source] for row, pool in zip(changed, pools) if generator in ("both", pool["generator"])]
        here = " ".join(percent(sum(column) / len(rows)) for column in zip(*rows))
        print(f"{source + ' orders, ' + generator:40s}{here:12s}{paper:12s}"
              f"{compare(here, paper)}")


if __name__ == "__main__":
    main()
