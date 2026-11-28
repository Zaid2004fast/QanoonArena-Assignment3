# MODEL_CARD.md — Group G19, training type A2 (QLoRA SFT, then DPO)

> Items marked **PENDING** are written by `notebooks/finetune_qlora.ipynb` into
> `results/training/G19_A2_training.json` and `report/figures/` when the Colab run finishes.

## Adapter
| Item | Value |
| --- | --- |
| Download link (Hugging Face or Google Drive) | **PENDING** — `https://huggingface.co/<hf-user>/qanoonarena-G19-A2` (printed by the last cell of the training notebook) |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from harness/config.yaml), loaded in 4-bit NF4 |
| Method | QLoRA SFT (2 epochs) then DPO (1 epoch) on the SFT adapter; `ref_model=None`, so the reference is the model with the adapter switched off |
| LoRA target modules | q, k, v, o, gate, up, down projections |
| Adapter hash (from the run manifest `adapter_hash`) | **PENDING** — copy `adapter_hash` from `results/G19_M0+A2_dev_s13.json` |

## Training data
| Item | Value |
| --- | --- |
| Source | `python -m harness.build_sft_data --out data_sft.jsonl` on the train split (prompts in the bot's exact format, M0 window memory) |
| Number of SFT examples | 1851 (T1 800, T2 358, T3 199, T4 307, T5 187), under the 2000 cap |
| Leakage check passed | `python -m harness.leakage_check data_sft.jsonl` → `OK: no overlap with evaluation questions.` |
| A2 only: number of preference pairs | 1851 (`data_dpo.stats.json`); `python -m harness.leakage_check data_dpo.jsonl` → `OK: no overlap with evaluation questions.` |
| A2 only: how the rejected answers were made | `python -m training.make_dpo_pairs` (seed 13). Chosen = gold reply. Rejected = one hard negative per prompt, each aimed at an error code: **near_miss_doc** 801 (E5: a different document that is in the prompt's own DOCUMENTS, same Act when possible, with its number put into the answer), **false_refusal** 289 (E7), **old_amendment** 192 (E2: an older amendment note/year, or "not amended", for T4), **adjacent_sec** 167 (E5: a neighbouring, unretrieved section ±1–3), **hallucinate** 165 (E6: a confident answer from the top retrieved document for T5), **bad_format** 155 (E8: the correct content as prose instead of JSON), **wrong_outcome** 82 (E5: T2 with the outcome swapped, e.g. dismissed→allowed). |

Reproduce: `python -m harness.build_sft_data --out data_sft.jsonl && python -m training.make_dpo_pairs`
(both deterministic; no GPU needed).

## Settings (must match harness/config.yaml)
| Setting | Value |
| --- | --- |
| Epochs | SFT 2 (config); DPO 1 (starter notebook) — see DEVIATIONS.md |
| LoRA r / alpha / dropout | 16 / 32 / 0.05 |
| Learning rate (SFT) | 2e-4, cosine, warm-up 3 % |
| DPO beta and learning rate (A2) | 0.1 / 5e-5 |
| Max sequence length | 2048 (DPO max prompt length 1792) |
| Batch | 1 × gradient accumulation 8, fp16, gradient checkpointing |
| Loss | completion-only (the long prompt is not trained on) |
| Seed | 13 |

## Cost
| Item | Value |
| --- | --- |
| GPU (e.g. Colab T4 16 GB) | **PENDING** (`gpu` in the training JSON) |
| Training time (wall clock) | **PENDING** (`sft_minutes` + `dpo_minutes`) |
| GPU-hours | **PENDING** (`gpu_hours`) |

## Training curves
SFT loss: `report/figures/sft_loss.png` — **PENDING**
DPO reward margin: `report/figures/dpo_margin.png` — **PENDING**

## Results on the practice set (mean of 3 seeds)
Filled from `python -m harness.summarize --group G19 --split dev` (never by hand).

| Version | Score | Accuracy | Citation F1 |
| --- | --- | --- | --- |
| M0+A0 | **PENDING** | | |
| M0+A2 | **PENDING** | | |

## Known failure cases
At least three wrong answers of the trained model, copied from `ERRORS.csv` (config `M0+A2` or
`M3+A2`) with their error code — **PENDING the GPU runs**. What we expect to check first, given how the
pairs were built:
- T4 questions about sections with many notes in the same year (several notes tie on the latest year);
- T3 questions whose gold section is a definition outranked by its punishment sections (E1, see MEMORY.md example 3);
- over-refusal (E7) on T2 questions whose judgment chunk in the prompt does not contain the outcome sentence.
