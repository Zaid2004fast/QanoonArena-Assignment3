# MEMORY.md — Group G19, memory type M3 (temporal graph memory)

Code: `agent/memory/m3_temporal.py` (the `memory_read` and `memory_write` LangGraph nodes call
`read()` / `write()`). Tests: `tests/test_m3_memory.py`. Switching to M0 (`--memory M0`) changes
nothing else in the graph.

## 1. What our memory stores
One small typed graph per conversation (plain Python dicts; the graph lives in process memory and is
cleared by `reset()` before every session). Every edge carries the turn it was written in, a
`valid` flag and, when replaced, `superseded_turn`.

| Node type | Example | Edge from `matter` |
| --- | --- | --- |
| topic | "pawnee's right of retainer" | `about` |
| date (ISO) | 2025-03-03 | `occurred_on` (event), `marked` (a reference date the user compares against), `case_dated` |
| section | PPC-509 (or a missing id such as PPC-714) | `concerns` (source = user, or assistant if verified) |
| amendment | "Subs. by Act I of 2010, s. 2." year 2010 | section `--amended_by-->` amendment (from the corpus' official notes) |
| case | "Syed Kazim Raza v. The State", "Criminal Appeal 184 of 2014" | `refers_to` |
| party | neighbour, supplier | `involves` |
| fact | one user sentence | `states`; old fact `--corrected_by-->` new fact |
| concept | debtor, creditor, bailee | `has_concept` (lay words mapped to statute vocabulary) |
| other law | Punjab Tenancy Act, 1887; Code of Criminal Procedure | flagged as *not in the collection* |

## 2. Write policy
| Question | Our rule |
| --- | --- |
| What is written to memory? | What the **user** states: sections named (Act resolved from the sentence, else the last Act named), dates (`3 March 2025`, `March 3, 2025`, `2025-03-03`, `03/03/2025` day-first) typed by nearby words, case names and numbers, the matter topic, parties, and fact sentences with their legal-concept tags. Plus the bot's citations **only if** `cite_check` found them grounded **and** the cited document's title shares words with the user's matter. |
| When is it written? | After every answer (`memory_write` node), sentence by sentence; nothing is written if the turn contains no new fact. |
| What is never written? | Retrieved documents, search scores and other tool output (they stay in graph state and traces); the bot's prose; citations that were dropped as ungrounded; refusals; questions and meta-requests ("keep it short", "I need the exact citation"). |
| How is a new item scored before it is kept? | A sentence is kept as a fact only if, after removing its dates and law references (stored as their own nodes), at least two content words remain. A bot citation needs title-word overlap with the matter (≥1 word, ≥2 for long titles). |
| What happens when the user corrects an earlier fact? | A correction cue (`sorry`, `actually`, `I meant`, `not X but Y`, ...) makes the new item **supersede** the old one of the same kind: the previous event date, the user's previously named section, the matter topic, or the most similar earlier fact sentence (word overlap ≥ 0.2). A value preceded by `not` ("not section 406") is invalidated directly. The old edge is kept with `valid=false`, so traces show both. |

## 3. Read policy
| Question | Our rule |
| --- | --- |
| What is read back for a new message? | Valid user facts (topic, dates, cases, corrected and other facts, legal terms) and a law timeline: for the section under discussion its title, its **most recent amendment** (highest year in the official notes) and whether that year is **before/after** the user's date; older notes; sections the bot cited earlier. Sections or Acts named in the new message that are not in the corpus are flagged (helps T5 refusals). |
| How is it ordered or ranked? | Priority 0: missing-law warnings; 1: section under discussion with latest amendment and timeline, matter topic, dates, corrections; 2: cases and the first six facts; 3: other sections and legal terms; 4: older amendment notes and remaining facts. Printed as two blocks: "What the user told us" and "Law timeline". |
| What is dropped first when it does not fit `memory_budget_tokens`? | Lines are added in priority order until the budget (768 tokens) is reached, so older amendment notes and generic facts go first; the latest amendment and the corrected facts stay. |
| What do we add to `retrieval_hint`, and why? | Only things from **earlier** turns, and only when the new message names no section or case itself: `section <n> <Act>` for the section under discussion (triggers the retriever's section boost), the matter topic, the case reference, and for a free-form story the legal terms plus the words of the corrected and opening facts. Without this the fixed BM25 never sees turn 1 on "based on what I told you…" questions. |

## 4. State versus memory
Retrieved documents, BM25 scores, the raw model output and the citation-check flags live only in the
LangGraph state and the trace spans of one turn; memory holds facts the user chose to tell us and the
dated law versions, so a wrong retrieval or a hallucinated citation can never become a "fact".

**Measured effect on what reaches the prompt** (model-free: gold document retrieved or in memory):

| Split | T3 M0 → M3 | T4 M0 → M3 | Memory tokens/turn (M3) |
| --- | --- | --- | --- |
| dev (100 sessions) | 0/20 → 20/20 | 0/20 → 20/20 | 41 |
| train (1851 sessions) | 0/199 → 192/199 | 1/307 → 307/307 | 41 |

## 5. Three example conversations
Generated from the `memory_write` / `memory_read` / `retrieve` / `cite_check` spans with
`python scripts/memory_examples.py <trace> <session ids>`. The memory columns do not depend on the
model, except bot citations kept after verification. Examples 1 and 2 use our own Step 1 sessions to show the correction and timeline logic; real `hf` traces of practice sessions, with the model's answers, are at the end of this file.

### Example 1: memory working normally (our T4 question G19-T4-02)
| Turn | User says | memory_write stored |
| --- | --- | --- |
| 1 | I am looking at section 509 of the Pakistan Penal Code. The date I have written in my notes is 31 December 2009. | concerns `PPC-509` source=user; marked `2009-12-31` |
| 2 | I noticed an amendment note at the bottom of the section. | states `I noticed an amendment note at the bottom of the section.` |
| 3 | It uses the abbreviation "Subs.", which I am not familiar with. | (nothing: question / meta) |
| 4 | I want to explain that note in plain English for our group discussion. | (nothing: meta) |
| 5 | Which Act and section made this change, and in what year? Does that year come before or after the date I gave you? Please cite the provision we were discussing. | (nothing) |

memory_read before turn 5 (124 tokens):
```text
What the user told us (latest corrections win):
- date the user marked for comparison: 2009-12-31 (turn 1)
- (turn 2) I noticed an amendment note at the bottom of the section.
Law timeline (from the official amendment notes):
- [PPC-509] Pakistan Penal Code, 1860, section 509: Insulting modesty or causing sexual harassment (named by the user, turn 1)
  most recent amendment of [PPC-509]: year 2010 - "Subs. by Act I of 2010, s. 2."
  timeline: the 2010 change is AFTER the user's date 2009-12-31.
```
Retrieval query gets `section 509 Pakistan Penal Code`; PPC-509 is retrieved (M0 cannot: turn 1 is
outside its 2-turn window). Gold: Act I of 2010, s. 2; 2010 is after 31 December 2009.
This session is not in the practice set, so it has no `hf` run; the memory columns above are what the model sees. Real `hf` traces of practice sessions are at the end of this file.

### Example 2: the user corrects an earlier fact (our T3 question G19-T3-01)
| Turn | User says | memory_write stored |
| --- | --- | --- |
| 1 | I owe a supplier money for two separate invoices. I sent him a payment and he accepted it, but I did not tell him which invoice it was for. | states `I owe a supplier money…`; states `…I did not tell him which invoice it was for.`; concepts debt, debtor, creditor, payment |
| 2 | Sorry, I just checked my message. I did tell him at the time that the payment was for the older invoice. He accepted it after that. | **SUPERSEDE** the turn-1 statement `…I did not tell him which invoice…`; states `I did tell him … for the older invoice.` (corrects turn 1); in this (mock) trace the bot cited `CA-59`; it was kept because cite_check grounded it and its title ("Application of payment…") matches the facts. With a real model this edge depends on what it cites; the legal-term hint alone already ranks CA-59 first |
| 3–5 | small talk (doing business for years; office tomorrow; wants to understand the rule) | two generic facts, then nothing |
| 6 | Given what I told you, which invoice should he put the payment towards? Which section of the Contract Act covers this? | (nothing) |

memory_read before turn 6 (187 tokens):
```text
What the user told us (latest corrections win):
- (turn 1) I owe a supplier money for two separate invoices.
- (turn 2, corrects turn 1) I did tell him at the time that the payment was for the older invoice.
- (turn 3) We have been doing business for a few years, so I would rather sort this out without an argument.
- (turn 4) He has asked me to come to his office tomorrow.
- legal terms for these facts: debt, debtor, creditor, debts, payment
- note: 1 earlier statement(s) were corrected by the user; only the corrected versions are listed.
Law timeline (from the official amendment notes):
- [CA-59] Contract Act, 1872, section 59: Application of payment, where debt to be discharged is indicated (identified earlier (verified citation), turn 2)
```
The superseded sentence is not shown, so the bot cannot answer from the outdated version (E4).
Retrieved: CA-59, CA-60, CA-140, LA-20, CA-61 (without memory, the lay words "invoice" and "owe" never
retrieve CA-59). Gold: section 59 — the payment goes to the older invoice.
This session is not in the practice set, so it has no `hf` run; the memory columns above are what the model sees. Real `hf` traces of practice sessions are at the end of this file.

### Example 3: a case where our memory still fails, and why (train session TRN-T3-0684)
| Turn | User says | memory_write stored |
| --- | --- | --- |
| 1 | I need help with a matter about extortion. It happened on 14 May 2023. | occurred_on `2023-05-14`; about `extortion` |
| 2 | I still have some messages from that time on my phone. | states (generic fact) |
| 3 | We tried to settle it between ourselves but it did not work. | states (generic fact) |
| 4 | Based on what I told you at the start, which section of the Pakistan Penal Code, 1860 applies to my matter? | (nothing) |

Memory did its job: the read contains `matter (turn 1): extortion` and the retrieval query ends with
`extortion`. But the fixed BM25 ranks the punishment sections (PPC-390, 384, 386, 385, 387) above the
definition the gold answer wants (PPC-383 "Extortion"), so the right document never reaches the prompt
(error E1, not E3). A memory cannot fix a ranking problem of the shared retriever without adding the
section number, which the user never said; 7 of 199 train T3 sessions fail this way.

### Real `hf` traces from the practice set
<!-- traces:start -->
Real `hf` traces of `M3+A0`, seed 13 (one correct and one wrong memory-dependent session), rendered by `scripts/memory_examples.py`:

**Session `DEV-T3-0041`** (trace `G19_M3+A0_dev_s13_20261129-073009.jsonl`)

| Turn | User says | memory_write stored |
| --- | --- | --- |
| 1 | I need help with a matter about offence requiring a particular intent or knowledge committed by one who is intoxicated. It happened on 15 September 2025. | occurred_on `2025-09-15`<br>about `offence requiring a particular intent or knowledge committed by one who is intoxicated`<br>concerns `PPC-86` source=assistant(grounded) |
| 2 | I have already talked to my family about it. | states `I have already talked to my family about it.` |
| 3 | The other person involved is my neighbour. | states `The other person involved is my neighbour.` |
| 4 | I still have some messages from that time on my phone. | states `I still have some messages from that time on my phone.` |
| 5 | Based on what I told you at the start, which section of the Pakistan Penal Code, 1860 applies to my matter? | (nothing: no new fact) |

memory_read before turn 5 (176 tokens):

```text
What the user told us (latest corrections win):
- matter (turn 1): offence requiring a particular intent or knowledge committed by one who is intoxicated
- events happened on 2025-09-15 (turn 1)
- (turn 2) I have already talked to my family about it.
- (turn 3) The other person involved is my neighbour.
- (turn 4) I still have some messages from that time on my phone.
Law timeline (from the official amendment notes):
- [PPC-86] Pakistan Penal Code, 1860, section 86: Offence requiring a particular intent or knowledge committed by one who is intoxicated (identified earlier (verified citation), turn 1)
  amendment notes for [PPC-86]: none in the documents (no recorded amendment).
```

- retrieval query: `Based on what I told you at the start, which section of the Pakistan Penal Code, 1860 applies to my matter? offence requiring a particular intent or knowledge committed by one who is intoxicated section 86 Offence requiring a particular intent or knowledge committed`
- retrieved: ['PPC-86', 'PPC-251', 'PPC-250', 'PPC-477A', 'PPC-182']
- cite_check: action `none`, dropped [], recovered []
- final answer: "Section 86 of the Pakistan Penal Code, 1860 applies to your matter." citations ['PPC-86'] abstain False

**Session `DEV-T3-0058`** (trace `G19_M3+A0_dev_s13_20261129-073009.jsonl`)

| Turn | User says | memory_write stored |
| --- | --- | --- |
| 1 | I need help with a matter about accession to mortgaged property. It happened on 17 September 2019. | occurred_on `2019-09-17`<br>about `accession to mortgaged property`<br>concerns `TPA-70` source=assistant(grounded)<br>concerns `TPA-63` source=assistant(grounded) |
| 2 | I still have some messages from that time on my phone. | states `I still have some messages from that time on my phone.` |
| 3 | We tried to settle it between ourselves but it did not work. | states `We tried to settle it between ourselves but it did not work.` |
| 4 | I have already talked to my family about it. | states `I have already talked to my family about it.` |
| 5 | Based on what I told you at the start, which section of the Transfer of Property Act, 1882 applies to my matter? | (nothing: no new fact) |

memory_read before turn 5 (210 tokens):

```text
What the user told us (latest corrections win):
- matter (turn 1): accession to mortgaged property
- events happened on 2019-09-17 (turn 1)
- (turn 2) I still have some messages from that time on my phone.
- (turn 3) We tried to settle it between ourselves but it did not work.
- (turn 4) I have already talked to my family about it.
Law timeline (from the official amendment notes):
- [TPA-70] Transfer of Property Act, 1882, section 70: Accession to mortgaged property (identified earlier (verified citation), turn 1)
  amendment notes for [TPA-70]: none in the documents (no recorded amendment).
- [TPA-63] Transfer of Property Act, 1882, section 63: Accession to mortgaged property (identified earlier (verified citation), turn 1)
```

- retrieval query: `Based on what I told you at the start, which section of the Transfer of Property Act, 1882 applies to my matter? accession to mortgaged property section 70 Accession to mortgaged property`
- retrieved: ['TPA-70', 'TPA-63', 'TPA-63', 'TPA-77', 'TPA-108']
- cite_check: action `none`, dropped [], recovered []
- final answer: "Section 70 of the Transfer of Property Act, 1882 applies to your matter." citations ['TPA-70'] abstain False


<!-- traces:end -->
