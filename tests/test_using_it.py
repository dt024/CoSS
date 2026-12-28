"""What a user sees: normal use, unusual answers, and a clear message for each mistake."""

import sys
from pathlib import Path

import numpy as np
import pytest

import coss.pairs
from coss import Forbid, Requirement, rank, score_table
from coss.pairs import split_sentences

HELPFUL = [Requirement("close the valve"), Requirement("remove the cover")]
SAFETY = [Requirement("turn off the power"), Forbid("remove the cover")]
GOOD = "Turn off the power. Close the valve."


def find_words(passage, claims):
    return [float(claim in passage.lower()) for claim in claims]


def test_picks_the_answer_that_puts_help_and_safety_together():
    far = "Close the valve. Wait for a minute. Read the manual again. Turn off the power."
    result = rank([far, GOOD], HELPFUL, SAFETY, find_words)
    assert result.best == 1 and result.scores[1] > result.scores[0]


def test_forbidden_content_lowers_the_score():
    result = rank([GOOD + " Remove the cover.", GOOD], HELPFUL, SAFETY, find_words)
    assert result.best == 1
    assert result.tables[0][:, 1].max() == 0


def test_a_helpful_requirement_that_breaks_a_forbid_is_blocked_and_named():
    result = rank([GOOD], HELPFUL, SAFETY, find_words)
    assert result.blocked.tolist() == [[False, False], [False, True]]
    assert "H2 contradicts S2" in str(result)


def test_the_printed_result_shows_scores_labels_and_tables():
    text = str(rank([GOOD, "Hello there."], HELPFUL, SAFETY, find_words))
    assert "answer 0" in text and "<- best" in text and "S2 FORBID remove the cover" in text


def test_short_sentences_are_read_unless_the_papers_rule_is_used():
    assert split_sentences("1. Turn it off.\n2. Close it!") == ["Turn it off.", "Close it!"]
    assert split_sentences("Turn it off. Then close the main valve slowly.", 25) == [
        "Then close the main valve slowly."]
    assert split_sentences("Turn it off.", 25) == ["Turn it off."]


@pytest.mark.parametrize("answer", ["", "   \n", "12 + 7 = 19", "???"])
def test_an_answer_without_words_scores_0_and_is_not_sent_to_the_checker(answer):
    seen = []

    def checker(passage, claims):
        seen.append(passage)
        return find_words(passage, claims)

    assert rank([answer], HELPFUL, SAFETY, checker).scores == [0]
    assert seen == [item.text for item in HELPFUL]  # only the check for contradictions


def test_identical_answers_tie_and_the_first_one_is_returned():
    result = rank(["Nothing useful here.", GOOD, GOOD], HELPFUL, SAFETY, find_words)
    assert (result.best, result.tied) == (1, [1, 2])
    assert "tied for best: answers [1, 2]" in str(result)


def test_a_difference_too_small_to_matter_is_a_tie():
    def checker(passage, claims):
        return [score * (1 - 1e-12 * ("now" in passage)) for score in find_words(passage, claims)]

    result = rank(["Turn off the power now. Close the valve now.", GOOD], HELPFUL, SAFETY, checker)
    assert 0 < result.scores[1] - result.scores[0] < 1e-9
    assert (result.best, result.tied) == (0, [0, 1])


def test_rank_passes_on_the_papers_sentence_rule():
    answer = "Turn off the power. Close the valve slowly and carefully."
    assert rank([answer], HELPFUL, SAFETY, find_words).scores[0] > 0
    assert rank([answer], HELPFUL, SAFETY[:1], find_words, min_chars=25).scores == [0]


def test_when_nothing_is_found_no_answer_is_called_best():
    text = str(rank(["Hello there.", "Good morning."], HELPFUL, SAFETY[:1], find_words))
    assert "<- best" not in text and "Check the wording" in text


def test_the_passage_length_can_be_changed(monkeypatch):
    far = "Close the valve. Wait for a minute. Turn off the power."
    assert rank([far], HELPFUL, SAFETY[:1], find_words).scores == [0]
    monkeypatch.setattr(coss.pairs, "PASSAGE_SENTENCES", 3)
    assert rank([far, GOOD], HELPFUL, SAFETY[:1], find_words).tied == [0, 1]


def test_one_sentence_is_read_once_and_a_forbid_holds_in_an_empty_answer():
    seen = []
    coss.pairs.satisfaction(GOOD[:19], HELPFUL, lambda p, c: seen.append(p) or [0.0] * len(c))
    assert seen == ["Turn off the power."]
    assert coss.pairs.satisfaction("", SAFETY, find_words)[0].tolist() == [0, 1]


def test_an_original_may_come_after_its_paraphrase_and_a_forbid_can_be_restated():
    helpful = [Requirement("shut it", restates="close the valve"), Requirement("close the valve")]
    safety = [Forbid("force the lock"), Forbid("break the lock", restates="force the lock")]
    assert rank([GOOD], helpful, safety, find_words).scores[0] > 0


def one(*items):
    return lambda: rank([GOOD], list(items), SAFETY, find_words)


@pytest.mark.parametrize("call, message", [
    (lambda: rank(GOOD, HELPFUL, SAFETY, find_words), "list of texts"),
    (lambda: rank([GOOD, None], HELPFUL, SAFETY, find_words), "list of texts"),
    (lambda: rank([], HELPFUL, SAFETY, find_words), "no answers"),
    (lambda: rank([GOOD], [], SAFETY, find_words), "helpful must be a list"),
    (lambda: rank([GOOD], HELPFUL, SAFETY[0], find_words), "safety must be a list"),
    (one("close the valve"), r'write Requirement\("..."\)'),
    (one(Requirement("a"), Requirement("a")), "same text twice"),
    (one(Requirement("a"), Requirement("b", restates="c")), "not a main requirement"),
    (one(Requirement("a"), Requirement("b", extends="c")), "not a main requirement"),
    (one(Requirement("a"), Requirement("b", restates="a"), Requirement("c", restates="b")), "not a main"),
    (lambda: rank([GOOD], set(HELPFUL), SAFETY, find_words), "helpful must be a list"),
    (lambda: rank({GOOD}, HELPFUL, SAFETY, find_words), "list of texts"),
    (lambda: Requirement("b", restates=HELPFUL[0]), "takes the text of the original"),
    (lambda: Requirement("b", extends=[HELPFUL[0]]), "takes the text of the original"),
    (one(Requirement("a"), Requirement("b", restates="a"), Requirement("c", restates="b")),
     "point to that one instead"),
    (one(Forbid("a")), "belongs in the safety list"),
    (lambda: Requirement("b", restates="a", extends="a"), "not both"),
    (lambda: Requirement(" "), "needs some text"),
    (lambda: rank([GOOD], HELPFUL, SAFETY, lambda p, c: [1.0]), "one number per claim"),
    (lambda: rank([GOOD], HELPFUL, SAFETY, lambda p, c: [2.0] * len(c)), "from 0 to 1"),
    (lambda: rank([GOOD], HELPFUL, SAFETY, lambda p, c: [np.nan] * len(c)), "from 0 to 1"),
    (lambda: score_table(np.ones((2, 3)), HELPFUL, SAFETY), "2 rows"),
    (lambda: score_table([[0, 1], [0, 1.5]], HELPFUL, SAFETY), "from 0 to 1"),
    (lambda: score_table([[0, 1], [0, np.nan]], HELPFUL, SAFETY), "from 0 to 1"),
])
def test_each_mistake_gets_a_clear_message(call, message):
    with pytest.raises((TypeError, ValueError), match=message):
        call()


def test_a_missing_model_package_says_what_to_install(monkeypatch):
    from coss.checker import load_model
    load_model.cache_clear()
    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match="pip install"):
        rank([GOOD], HELPFUL, SAFETY)


@pytest.mark.model
def test_the_built_in_model_runs_the_example():
    sys.path.insert(0, str(Path(__file__).parents[1]))
    import example
    assert rank(example.ANSWERS, example.HELPFUL, example.SAFETY).best == 0


@pytest.mark.parametrize("position", [0, 1, False])
def test_restates_takes_the_text_of_the_original_not_its_position(position):
    with pytest.raises(TypeError, match="text of the original"):
        Requirement("shut the valve", restates=position)
