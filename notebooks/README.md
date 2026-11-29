# Running the GPU part (G19)

Everything that needs a GPU is in these notebooks. Each one is resumable and pushes its results to
GitHub by itself. Free Colab gives each Google account a few GPU hours per day, so split the work
across accounts.

| Notebook | What it does | Needs |
| --- | --- | --- |
| `finetune_qlora.ipynb` | A2 training: SFT (1 epoch) then DPO (400 pairs); uploads the adapter to `<your-hf-user>/qanoonarena-G19-A2` | T4, secrets `GITHUB_TOKEN` + `HF_TOKEN` |
| `run_experiments.ipynb` | V3 M0+A2 and V4 M3+A2 on the practice set, the memory ablation, the secret test if present | T4, secret `GITHUB_TOKEN`; set `ADAPTER_PATH` |
| `run_baselines.ipynb` | V1 M0+A0 and V2 M3+A0 (**already done**, 3 seeds) | — |
| `kaggle_g19.ipynb` | all of the above in one Kaggle job (T4 x2) | Kaggle secrets |

## Colab, on your own Google account

1. Open `https://colab.research.google.com/github/Zaid2004fast/QanoonArena-Assignment3/blob/main/notebooks/<notebook>`
   (File > Open notebook > GitHub, tick "Include private repos" the first time).
2. Runtime > Change runtime type > **T4 GPU**.
3. Secrets (key icon, left bar), each with **Notebook access** switched on:
   - `GITHUB_TOKEN`: a GitHub classic token with the `repo` scope (github.com/settings/tokens);
   - `HF_TOKEN` (training only): a Hugging Face **write** token (huggingface.co/settings/tokens).
4. **Runtime > Run all**. Approve the Google Drive prompt. Keep the tab open (Colab drops idle tabs).

Order: first `finetune_qlora.ipynb` (about 2-2.5 h). Its last cells print the adapter id. Then
`run_experiments.ipynb` with `ADAPTER_PATH = "<that id>"`. To share the evaluation between two
people, set `RUN_SEEDS = (13,)` on one account and `RUN_SEEDS = (42, 2026)` plus `RUN_ABLATION = False`
on the other (about 45 min per version per seed).

If a notebook stops (disconnect, GPU limit), open it again and Run all: finished work is skipped.
