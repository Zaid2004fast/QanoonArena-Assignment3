# DEVIATIONS.md — Group G19

**Changes to the fixed controls: None.** `harness/` and `harness/config.yaml` are byte-for-byte the
starter versions (the CI job checks this on every push). Model, corpus, retriever settings, prompt cap
(3072), memory budget (768), decoding, training limits and the three seeds 13 / 42 / 2026 are unchanged.

For transparency, the points below are not changes to the fixed controls, but a reader might ask about them:

| Date | What | Why | Which results it affects |
| --- | --- | --- | --- |
| 2026-11-28 | The course corpus is tracked in `course_data/corpus/` (byte-identical to the starter files, `corpus_hash 6e449a2a1669`) and copied into `harness/corpus/` by CI and the notebooks; `harness/corpus/*.jsonl` stays gitignored. | Keeps `harness/` byte-identical (CI checks it) while letting the automatic test and Colab run. The repository is private and shared only with course staff. | None |
| 2026-11-28 | Memory ablation (Step 5 item 2) runs `M3+A2` with `QA_M3_BUDGET=256` (a smaller budget, still inside the fixed 768 cap) and with `QA_M3_NO_LAW=1` (law layer off), under the group ids `G19abl256` and `G19ablnolaw`. Seed 13 only. | Required ablation; separate group ids keep these runs out of the main 2x2 table and the trace bundle. | Only the ablation table |
| 2026-11-28 | DPO stage: 1 epoch on the SFT adapter (the starter notebook's setting); SFT uses `epochs: 2` from config.yaml. DPO pairs come from `training/make_dpo_pairs.py` (hard negatives) instead of the notebook's random-document rule, as the notebook invites. | Starter notebook default for DPO; pair rule documented in MODEL_CARD.md. | `M0+A2`, `M3+A2` |
| 2026-11-29 | `requirements.txt` pins `transformers>=4.51,<5`. | Colab now installs transformers 5.x, where `apply_chat_template(..., return_tensors="pt")` returns a dict instead of a tensor, so the unchanged harness backend (`harness/backends.py`) crashed on `ids.shape`. The pin restores the behaviour the harness was written for; no harness file or setting changed. | None (environment only) |
