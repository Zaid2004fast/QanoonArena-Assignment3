# MODEL_CARD.md — Group G19, training type A2 (QLoRA SFT, then DPO)

## Adapter
| Item | Value |
| --- | --- |
| Download link | **https://huggingface.co/SyedMuhammadHassan/qanoonarena-G19-A2** (public); backup in the training account's Drive at `MyDrive/qanoonarena/G19_A2_adapter` |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from harness/config.yaml), 4-bit NF4, float16 compute |
| Method | QLoRA SFT, then DPO on the SFT adapter (`ref_model=None`: the reference is the model with the adapter switched off) |
| LoRA target modules | q, k, v, o, gate, up, down projections (504 trainable tensors, kept in float32) |
| Adapter id in the run manifests (`adapter_hash`) | `SyedMuhammadHassan/qanoonarena-G19-A2` (every A2 run loads the same Hub id) |

## Training data
| Item | Value |
| --- | --- |
| Source | `python -m harness.build_sft_data --out data_sft.jsonl` on the train split (prompts in the bot's exact format, M0 window memory) |
| Number of SFT examples | 1851 (T1 800, T2 358, T3 199, T4 307, T5 187), under the 2000 cap |
| Leakage check | `python -m harness.leakage_check data_sft.jsonl` → `OK: no overlap with evaluation questions.` (also on the DPO file) |
| A2: preference pairs | 1851 built by `python -m training.make_dpo_pairs` (seed 13); **400 used** (random subset, seed 13) |
| A2: how the rejected answers were made | One hard negative per prompt, each aimed at an error code: **near_miss_doc** 801 (E5: another document from the prompt's own DOCUMENTS, same Act when possible, its number put into the answer), **false_refusal** 289 (E7), **old_amendment** 192 (E2: an older amendment note/year, or "not amended", for T4), **adjacent_sec** 167 (E5: a neighbouring unretrieved section), **hallucinate** 165 (E6: a confident answer from the top document for T5), **bad_format** 155 (E8: right content as prose), **wrong_outcome** 82 (E5: T2 outcome swapped) |

Reproduce (no GPU): `python -m harness.build_sft_data --out data_sft.jsonl && python -m training.make_dpo_pairs`.
Training: `notebooks/finetune_qlora.ipynb` (Colab) or `training/train_a2.py` (any CUDA machine).

## Settings
| Setting | Value |
| --- | --- |
| SFT | **1 epoch = 232 optimizer steps** (config: 2 epochs; see DEVIATIONS.md), lr 2e-4 cosine, warm-up 3 %, batch 1 × grad-accum 8, max length 2048, completion-only loss |
| DPO | 1 epoch on **400 pairs = 50 steps**, β 0.1, lr 5e-5, batch 1 × grad-accum 8, **max length 1024** (DOCUMENTS block trimmed to 2400 characters; see DEVIATIONS.md) |
| LoRA r / alpha / dropout | 16 / 32 / 0.05 |
| Precision | base 4-bit NF4 + float16 compute, LoRA weights float32, fp16 mixed precision |
| Seed | 13 |
| Libraries | transformers 4.x (pinned `<5`, see DEVIATIONS.md), TRL, PEFT, bitsandbytes |

## Cost
| Item | Value |
| --- | --- |
| GPU | Colab **Tesla T4** 16 GB (free tier) |
| SFT | steps 1–100 in one session (~43 min), steps 100–232 resumed from that checkpoint (69.5 min) ≈ **113 GPU-minutes** |
| DPO | **46.4 GPU-minutes** |
| GPU-hours for the adapter | **≈ 2.65** (the training log in `results/training/G19_A2_training.json` records 1.93 h, the resumed session only) |
| Lost to free-tier limits | ≈ 1.5 GPU-hours: one SFT run dropped at step 94 with no checkpoint, one stopped at step 240 when the 5 GB school Drive filled (resumed from step 100), and two DPO attempts that ran out of memory |

## Training curves
![SFT loss](report/figures/sft_loss.png)
![DPO reward margin](report/figures/dpo_margin.png)

SFT loss fell from **1.19** (step 10) to **0.16** (step 230). The DPO reward margin (log-probability of the
chosen minus the rejected answer, relative to the reference) rose from **1.85** to **7.31** over 50 steps:
the model learned to prefer the gold answer over the hard negatives.

## Results on the practice set (mean of the seeds available)
<!-- results:start -->
| Version | Score | Accuracy | Citation F1 | Seeds |
| --- | --- | --- | --- | --- |
| M0+A0 | 63.50 | 0.650 | 0.591 | 3 |
| M0+A2 | 56.86 | 0.523 | 0.371 | 3 |
| M3+A0 | 94.94 | 0.913 | 0.936 | 3 |
| M3+A2 | 90.43 | 0.863 | 0.817 | 3 |

**Known failure cases of the trained model (from ERRORS.csv):**

- `M0+A2` seed 13, `DEV-T2-0034` turn 1: **E1**: right document, but the retrieved chunks lack the answer ['dismissed']
- `M0+A2` seed 13, `DEV-T3-0042` turn 5: **E1**: right document, but the retrieved chunks lack the answer ['338E']
- `M0+A2` seed 13, `DEV-T3-0045` turn 4: **E3**: fact from turn(s) [1] not in the prompt; gold ['PPC-145'] not retrieved
- `M0+A2` seed 13, `DEV-T3-0060` turn 5: **E1**: right document, but the retrieved chunks lack the answer ['107']
<!-- results:end -->
