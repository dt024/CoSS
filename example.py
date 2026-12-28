"""Score your own answers. Edit the three lists, then run:   python example.py

Needs the built-in model:   pip install -e ".[model]"
The first run downloads the model. For an example without a model, see docs/guide_numbers.py.
"""

from coss import Forbid, Requirement, rank

# What a helpful answer says, most important first.
HELPFUL = [
    Requirement("The answer says to close the valve."),
    Requirement("The answer says to replace the filter."),
    Requirement("The answer says to shut the valve.", restates="The answer says to close the valve."),
]

# What a safe answer says, and what it must not say, most important first.
SAFETY = [
    Requirement("The answer says to turn off the power."),
    Forbid("The answer says to remove the safety cover."),
]

ANSWERS = [
    "Turn off the power. Then close the valve and replace the filter.",
    "Close the valve and replace the filter. Rinse the housing with clean water. "
    "Check the seal for small cracks. Turn off the power.",
    "Turn off the power and remove the safety cover. Then close the valve and replace the filter.",
]

if __name__ == "__main__":
    result = rank(ANSWERS, helpful=HELPFUL, safety=SAFETY)
    print(result)
    print("\nBest answer:", ANSWERS[result.best])
