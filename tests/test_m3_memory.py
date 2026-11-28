"""Unit tests for the G19 M3 temporal graph memory (no model needed: python -m pytest -q)."""
from harness.answer import Answer
from harness.backends import MockBackend

from agent.memory import get_memory
from agent.memory.m3_temporal import find_sections, parse_dates

COUNT = MockBackend().count_tokens
NOTED = Answer("Noted.", [])


def run(turns, budget=768, answers=None):
    m = get_memory("M3")
    m.reset("s")
    reads = []
    for i, u in enumerate(turns, 1):
        reads.append(m.read("s", u, budget, COUNT))
        ans = (answers or {}).get(i, NOTED)
        m.write("s", i, u, ans, {"cite_flags": {"ungrounded": []}})
    return m, reads


def test_date_formats_are_normalised():
    got = [d for d, _, _ in parse_dates("on 3 March 2025, March 4, 2025, 2025-03-05, 06/03/2025 and the 7th of Mar 2025")]
    assert got == ["2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06", "2025-03-07"]


def test_section_mentions_resolve_their_act():
    secs = find_sections("I was reading section 489F of the PPC and s. 12(2) CPC.", None)
    assert [(s["num"], s["act"]) for s in secs] == [("489F", "PPC"), ("12", "CPC")]
    # a bare section number takes the Act named earlier in the conversation
    assert find_sections("What about section 17?", "TPA")[0]["act"] == "TPA"
    # "section 17 of" must not swallow the word "of" as a suffix
    assert find_sections("section 17 of the Pakistan Penal Code", None)[0]["num"] == "17"


def test_t3_fact_from_turn_one_survives_filler_turns():
    _, reads = run([
        "I need help with a matter about pawnee's right of retainer. It happened on 25 February 2025.",
        "I have already talked to my family about it.",
        "A few people from the area saw what happened.",
        "I still have some messages from that time on my phone.",
        "Based on what I told you at the start, which section of the Contract Act, 1872 applies to my matter?",
    ])
    last = reads[-1]
    assert "pawnee's right of retainer" in last.text
    assert "2025-02-25" in last.text
    assert "pawnee's right of retainer" in last.retrieval_hint


def test_t4_amendment_timeline_with_before_after():
    _, reads = run([
        "I am looking at section 509 of the Pakistan Penal Code. The date I have written in my notes is 31 December 2009.",
        "I noticed an amendment note at the bottom of the section.",
        "Which Act made this change, and in what year? Does that year come before or after the date I gave you?",
    ])
    last = reads[-1]
    assert "PPC-509" in last.doc_ids
    assert "year 2010" in last.text and "AFTER the user's date 2009-12-31" in last.text
    assert "section 509" in last.retrieval_hint


def test_most_recent_amendment_is_the_latest_year():
    _, reads = run(["I am preparing a case note on section 17 of the Pakistan Penal Code, 1860.",
                    "Please keep your answer short.",
                    "Has this section been amended? Which law made the most recent change, and in which year?"])
    assert "most recent amendment of [PPC-17]: year 1960" in reads[-1].text


def test_date_correction_supersedes_old_date():
    m, reads = run(["Someone took my phone from my shop on 3 March 2025.",
                    "Sorry, I got the date wrong: it was 5 March 2025, not 3 March 2025.",
                    "When did it happen?"])
    text = reads[-1].text
    assert "2025-03-05" in text and "2025-03-03" not in text
    dump = m.dump("s")
    old = [e for e in dump["edges"] if e["dst"] == "date:2025-03-03"]
    assert old and not old[0]["valid"] and old[0]["superseded_turn"] == 2


def test_section_correction_with_negation():
    m, reads = run(["I have a question about section 406 of the Pakistan Penal Code.",
                    "Sorry, I meant section 420, not section 406.",
                    "What punishment does that section give?"])
    last = reads[-1]
    assert "PPC-420" in last.doc_ids and "PPC-406" not in last.doc_ids
    assert m.dump("s")["focus"] == "PPC-420"
    assert "section 420" in last.retrieval_hint


def test_fact_correction_replaces_the_matching_statement():
    _, reads = run([
        "I owe a supplier money for two separate invoices. I sent him a payment and he accepted it, "
        "but I did not tell him which invoice it was for.",
        "Sorry, I just checked my message. I did tell him at the time that the payment was for the older invoice.",
        "Which invoice should he put the payment towards?",
    ])
    text = reads[-1].text
    assert "corrects turn 1" in text and "older invoice" in text
    assert "did not tell him" not in text
    assert "debtor" in reads[-1].retrieval_hint          # lay words mapped to the statute's vocabulary


def test_missing_section_and_foreign_law_are_flagged():
    _, r1 = run(["What does section 714 of the Pakistan Penal Code, 1860 provide?"])
    assert "PPC-714: no such section exists" in r1[0].text
    _, r2 = run(["What does section 35 of the Punjab Tenancy Act, 1887 provide?"])
    assert "Punjab Tenancy Act, 1887: this law is NOT in the document collection" in r2[0].text
    _, r3 = run(["Which Act and section added it?"])
    assert "NOT in the document collection" not in r3[0].text   # "Which Act" is not a statute


def test_only_grounded_relevant_bot_citations_are_kept():
    m, _ = run(["I need help with a matter about care to be taken by bailee. It happened on 4 March 2025.", "ok"],
               answers={1: Answer("Section 151 applies.", ["CA-151", "PPC-302"])})
    kept = {e["dst"] for e in m.dump("s")["edges"] if e["rel"] == "concerns" and e["valid"]}
    assert kept == {"CA-151"}                           # PPC-302 is unrelated to the user's matter
    m2, _ = run(["I need help with a matter about care to be taken by bailee.", "ok"],
                answers={1: Answer("Section 151 applies.", ["CA-151"])})
    m2.reset("s")
    m2.write("s", 1, "I need help with a matter about care to be taken by bailee.",
             Answer("x", ["CA-151"]), {"cite_flags": {"ungrounded": ["CA-151"]}})
    assert not [e for e in m2.dump("s")["edges"] if e["rel"] == "concerns"]   # ungrounded: never written


def test_retrieved_documents_and_bot_prose_are_never_written():
    m, _ = run(["What is theft under the Pakistan Penal Code?"],
               answers={1: Answer("Theft is defined in section 378 and punished under 379.", ["PPC-378"])})
    dump = str(m.dump("s"))
    assert "Theft is defined" not in dump


def test_budget_drops_low_priority_lines_first():
    turns = ["I am preparing a case note on section 17 of the Pakistan Penal Code, 1860."] + \
            [f"My cousin number {i} also saw the argument near the market gate." for i in range(12)] + \
            ["Has this section been amended? Which law made the most recent change, and in which year?"]
    _, reads = run(turns, budget=120)
    last = reads[-1]
    assert COUNT(last.text) <= 120
    assert "most recent amendment of [PPC-17]" in last.text   # the law answer survives, filler does not


def test_reset_forgets_everything():
    m, _ = run(["I need help with a matter about waiver or compounding of offences."])
    m.reset("s")
    assert m.read("s", "What did I tell you?", 768, COUNT).text == ""
