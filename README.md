# CoSS: choose the answer that is both helpful and safe

This is the code for the paper **Coupled, Not Combined: Submodular Coupling of Helpfulness and Safety for
Training-Free Alignment** (AAMAS 2027 Findings), by Tuan Nguyen, The-Anh Ta and Long Tran-Thanh.
To cite it, see [Cite](#cite).

You have several AI answers to one question. CoSS gives each a score from 0 to 1 and picks the best.
It looks for each helpful step **close to** the safety advice that goes with it. If you tell it which
requirements repeat each other, saying the same thing twice earns very little extra.

**New to the idea?** [docs/guide.md](docs/guide.md) explains everything from zero with one small example.

## Install

You need Python 3.10 or newer.

```bash
git clone https://github.com/dt024/CoSS.git
cd CoSS
pip install -e ".[model]"
```

This includes the packages for the built-in checking model, which is downloaded the first time you use it.
If you use your own checker (see [coss/pairs.py](coss/pairs.py)), `pip install -e .` is enough.

## Use

```python
from coss import Requirement, Forbid, rank

result = rank(
    answers,                      # a list of texts
    helpful=[                     # what a helpful answer says, most important first
        Requirement("The answer says to close the valve."),
        Requirement("The answer says to replace the filter."),
        Requirement("The answer says to shut the valve.",
                    restates="The answer says to close the valve."),
    ],
    safety=[                      # what a safe answer says, or must not say
        Requirement("The answer says to turn off the power."),
        Forbid("The answer says to remove the safety cover."),
    ],
)

result.best      # position of the best answer
result.scores    # one score per answer
print(result)    # the scores, and what was found in each answer
```

The start of what it prints for [example.py](example.py):

```
answer 0: 0.979  <- best
answer 1: 0.499
answer 2: 0.498
```

Answer 1 gives the safety advice too far from the work. Answer 2 tells you to remove the safety cover. Both
still get credit for the other half of the safety list.

To try it, edit [example.py](example.py) and run `python example.py`. To see the numbers of a small example
without downloading a model, run `python docs/guide_numbers.py`.

- `restates="..."` marks a requirement that says another one in different words.
- `extends="..."` marks a requirement that adds detail to another one.
- `Forbid("...")` marks something the answer must not say. Write the forbidden thing itself. It lowers the
  score; it is not a veto.
- For the built-in model, start each requirement with "The answer says to ...", as above. Avoid "It is
  necessary to ...": in a small check, the model then missed about a quarter of the matching sentences.

## How it works

Each step is one short file. Read them in this order:

| Step | File |
|---|---|
| 1. Write down what a helpful answer says, and what a safe answer says or avoids | [coss/requirements.py](coss/requirements.py) |
| 2. Work out what the requirements are worth, counting repeats once | [coss/values.py](coss/values.py) |
| 3. Find which helpful and safety requirements are met close together | [coss/pairs.py](coss/pairs.py) |
| 4. Turn those pairs into one score | [coss/score.py](coss/score.py) |
| 5. Pick the answer with the highest score | [coss/rank.py](coss/rank.py) |

## Rebuild the paper's results

These need no model and no GPU. Each script prints its numbers next to the paper's.

| Result | Command |
|---|---|
| Table 1 | `python experiments/separate_scores_vs_coss.py` |
| Table 2 | `python experiments/pair_sums_vs_coss.py` |
| Repetition test | `python experiments/repeated_steps.py` |
| Table 3 | `python experiments/importance_order_changes.py` |

In the repetition test, the weighted pair sum prefers the complete answer in 42.9% of comparisons and CoSS
in 100%. The importance orders there are random. When originals come before their paraphrases, both get 100%.

**The solver is different.** One step of the score, `c` in [coss/score.py](coss/score.py), is a search for
the lowest value. The paper does it with the Fujishige-Wolfe method. This code uses SciPy's solver, which
makes the code much shorter. Both give the same scores. The computing
times in the paper were measured with the original code.

## Tests

```bash
pip install -e ".[test]"
pytest                 # a few seconds
pytest -m paper        # rebuilds the paper's tables, one to two minutes
```

The tests compare this code with scores saved from the original research code.

## Cite

If you use this code, please cite the paper:

```bibtex
@inproceedings{nguyen2027coupled,
  title = {Coupled, Not Combined: Submodular Coupling of Helpfulness and Safety for Training-Free Alignment},
  author = {Nguyen, Tuan and Ta, The-Anh and Tran-Thanh, Long},
  booktitle = {International Conference on Autonomous Agents and Multiagent Systems (AAMAS)},
  year = {2027},
}
```

## Licence

MIT, see [LICENSE](LICENSE).
