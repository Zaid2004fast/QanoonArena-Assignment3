"""Unit tests for the G19 citation monitor (normalise, drop, recover)."""
import pytest

from harness.answer import Answer
from harness.common import Corpus

from agent.cite_check import check


@pytest.fixture(scope="module")
def corpus():
    return Corpus()


def test_grounded_citations_pass_unchanged(corpus):
    a = Answer("Section 379 punishes theft.", ["PPC-379"])
    out, flags = check(a, {"PPC-379", "PPC-378"}, corpus)
    assert out.citations == ["PPC-379"] and flags["action"] == "none" and flags["n_ungrounded"] == 0


def test_unseen_and_nonexistent_citations_are_dropped(corpus):
    a = Answer("See the law.", ["PPC-379", "PPC-302", "PPC-9999"])
    out, flags = check(a, {"PPC-379"}, corpus)
    assert out.citations == ["PPC-379"]
    assert flags["action"] == "dropped" and set(flags["dropped"]) == {"PPC-302", "PPC-9999"}
    assert flags["n_ungrounded"] == 2


def test_near_miss_formats_are_normalised(corpus):
    a = Answer("x", ["PPC 379", "section 59 of the Contract Act", "[SHC-100015#2]"])
    out, flags = check(a, {"PPC-379", "CA-59", "SHC-100015"}, corpus)
    assert out.citations == ["PPC-379", "CA-59", "SHC-100015"]
    assert flags["action"] == "repaired"


def test_section_named_in_text_is_recovered_only_if_retrieved(corpus):
    a = Answer("Section 170 of the Contract Act, 1872 lets the bailee retain the goods.", [])
    out, flags = check(a, {"CA-170"}, corpus)
    assert out.citations == ["CA-170"] and flags["recovered"] == ["CA-170"]
    out2, _ = check(a, {"CA-171"}, corpus)          # not seen this turn: not added
    assert out2.citations == []


def test_refusals_are_not_given_citations(corpus):
    a = Answer("I am not sure; section 170 of the Contract Act may be relevant.", [], abstain=True)
    out, _ = check(a, {"CA-170"}, corpus)
    assert out.citations == [] and out.abstain
