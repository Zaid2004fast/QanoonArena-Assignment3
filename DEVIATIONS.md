# DEVIATIONS.md — Group G19

**Changes to the fixed controls: two, both in the training budget (A2 only), forced by free-GPU limits. See the first two rows.** `harness/` and `harness/config.yaml` are byte-for-byte the
starter versions (the CI job checks this on every push). Model, corpus, retriever settings, prompt cap
(3072), memory budget (768), decoding, training limits and the three seeds 13 / 42 / 2026 are unchanged.

Rows marked *training budget* change a fixed control; the others are not changes to the fixed controls but are listed for transparency.

| Date | What | Why | Which results it affects |
| --- | --- | --- | --- |
| 2026-11-29 | *training budget*: SFT ran **1 epoch** (232 optimizer steps) instead of `epochs: 2` (464). It was resumed from the step-100 checkpoint of an interrupted run, with a cosine schedule that ends at step 232. | Free Colab GPU limits: the first account was blocked after ~3 GPU-hours (one run lost at step 94 to a disconnect, a second stopped at step 240 when its 5 GB school Drive filled), and the remaining runs had to fit the deadline. SFT loss had already plateaued near 0.2 by step 100. | `M0+A2`, `M3+A2` |
| 2026-11-29 | *training budget*: DPO used a random **400 of the 1851** preference pairs (seed 13), 1 epoch. | Same GPU limits; DPO costs about twice an SFT step. | `M0+A2`, `M3+A2` |
| 2026-11-28 | The course corpus is tracked in `course_data/corpus/` (byte-identical to the starter files, `corpus_hash 6e449a2a1669`) and copied into `harness/corpus/` by CI and the notebooks; `harness/corpus/*.jsonl` stays gitignored. | Keeps `harness/` byte-identical (CI checks it) while letting the automatic test and Colab run. The repository is private and shared only with course staff. | None |
| 2026-11-28 | Memory ablation (Step 5 item 2) runs `M3+A2` with `QA_M3_BUDGET=256` (a smaller budget, still inside the fixed 768 cap) and with `QA_M3_NO_LAW=1` (law layer off), under the group ids `G19abl256` and `G19ablnolaw`. Seed 13 only. | Required ablation; separate group ids keep these runs out of the main 2x2 table and the trace bundle. | Only the ablation table |
| 2026-11-28 | DPO stage: 1 epoch on the SFT adapter (the starter notebook's setting); SFT uses `epochs: 2` from config.yaml. DPO pairs come from `training/make_dpo_pairs.py` (hard negatives) instead of the notebook's random-document rule, as the notebook invites. | Starter notebook default for DPO; pair rule documented in MODEL_CARD.md. | `M0+A2`, `M3+A2` |
| 2026-11-29 | `requirements.txt` pins `transformers>=4.51,<5`. | Colab now installs transformers 5.x, where `apply_chat_template(..., return_tensors="pt")` returns a dict instead of a tensor, so the unchanged harness backend (`harness/backends.py`) crashed on `ids.shape`. The pin restores the behaviour the harness was written for; no harness file or setting changed. | None (environment only) |
