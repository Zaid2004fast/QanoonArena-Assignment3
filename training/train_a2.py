"""A2 training (QLoRA SFT, then DPO) as a plain script, for Kaggle or any CUDA machine.

    HF_TOKEN=... python training/train_a2.py --sft-epochs 1 --dpo-pairs 400

Same recipe as notebooks/finetune_qlora.ipynb (settings from harness/config.yaml):
  * data: harness.build_sft_data + leakage check, training.make_dpo_pairs + leakage check;
  * base model in 4-bit NF4 with float16 compute; trainable LoRA weights kept in float32;
  * checkpoints go to private Hugging Face repos and a re-run resumes from them; a finished
    SFT adapter is stored on the Hub so a re-run skips SFT;
  * the final A2 adapter is uploaded to <user>/qanoonarena-G19-A2 (public, for the TA);
  * results/training/G19_A2_training.json and report/figures/{sft_loss,dpo_margin}.png are written.
--sft-epochs and --dpo-pairs are the compute budget we could afford (see DEVIATIONS.md).
"""
from __future__ import annotations

import argparse
import glob
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
GROUP = "G19"


def sh(cmd: list[str]) -> str:
    print("$", " ".join(cmd), flush=True)
    out = subprocess.run(cmd, capture_output=True, text=True)
    print(out.stdout[-2000:], out.stderr[-2000:], flush=True)
    if out.returncode:
        raise SystemExit(f"command failed: {' '.join(cmd)}")
    return out.stdout


def make_args(cls, **kw):
    """Pass only the settings this TRL version knows (names changed between versions)."""
    names = set(getattr(cls, "__dataclass_fields__", {})) or set(inspect.signature(cls).parameters)
    if "max_length" not in names and "max_seq_length" in names and "max_length" in kw:
        kw["max_seq_length"] = kw.pop("max_length")
    dropped = [k for k in kw if k not in names]
    if dropped:
        print("note: this TRL version ignores", dropped, flush=True)
    return cls(**{k: v for k, v in kw.items() if k in names})


def make_trainer(cls, **kw):
    params = inspect.signature(cls.__init__).parameters
    if "processing_class" not in params and "processing_class" in kw:
        kw["tokenizer"] = kw.pop("processing_class")
    return cls(**kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-epochs", type=int, default=1)
    ap.add_argument("--dpo-pairs", type=int, default=400)
    a = ap.parse_args()

    import yaml
    import torch
    import transformers
    from datasets import Dataset
    from huggingface_hub import HfApi, snapshot_download
    from packaging.version import Version
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cfg = yaml.safe_load(open("harness/config.yaml"))
    T, BASE, SEED = cfg["training"], cfg["model"]["base_model"], cfg["seeds"][0]
    assert torch.cuda.is_available(), "needs a CUDA GPU"
    gpu = torch.cuda.get_device_name(0)
    api = HfApi()
    user = api.whoami()["name"]
    SFT_CKPT, DPO_CKPT = f"{user}/qanoonarena-{GROUP}-sft-checkpoints", f"{user}/qanoonarena-{GROUP}-dpo-checkpoints"
    A1_HUB, A2_HUB = f"{user}/qanoonarena-{GROUP}-A1-sft", f"{user}/qanoonarena-{GROUP}-A2"
    print(f"GPU {gpu} | HF user {user} | transformers {transformers.__version__}", flush=True)
    os.makedirs("results/training", exist_ok=True)
    os.makedirs("report/figures", exist_ok=True)
    meta_path = Path(f"results/training/{GROUP}_A2_training.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update(group=GROUP, train_type="A2", base_model=BASE, gpu=gpu, seed=SEED, settings=T,
                sft_epochs_run=a.sft_epochs, dpo_pairs_used=a.dpo_pairs, platform="kaggle" if os.path.exists("/kaggle") else "other")

    # ---------------------------------------------------------------- data + leakage checks
    if not Path("data_sft.jsonl").exists():
        sh([sys.executable, "-m", "harness.build_sft_data", "--out", "data_sft.jsonl"])
    meta["sft_leakage_check"] = sh([sys.executable, "-m", "harness.leakage_check", "data_sft.jsonl"]).strip()
    sh([sys.executable, "-m", "training.make_dpo_pairs", "--seeds", "data_sft.dpo_seed.jsonl", "--out", "data_dpo.jsonl"])
    meta["dpo_leakage_check"] = sh([sys.executable, "-m", "harness.leakage_check", "data_dpo.jsonl"]).strip()
    rows = [json.loads(l) for l in open("data_sft.jsonl", encoding="utf-8")]
    sft_ds = Dataset.from_list([{"prompt": r["messages"][:-1], "completion": [r["messages"][-1]]} for r in rows]).shuffle(seed=SEED)
    pairs = [json.loads(l) for l in open("data_dpo.jsonl", encoding="utf-8")]
    meta.update(sft_examples=len(sft_ds), dpo_pairs=len(pairs),
                dpo_pair_types=json.load(open("data_dpo.stats.json"))["by_negative_type"])

    # ---------------------------------------------------------------- model helpers
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    dtype_kw = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"

    def load_base():
        m = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={"": 0},
                                                 **{dtype_kw: torch.float16})
        m.config.use_cache = False
        return m

    def lora_to_fp32(m):
        n = 0
        for _, p in m.named_parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
                n += 1
        print(f"{n} trainable tensors kept in float32; base dtype {next(m.parameters()).dtype}", flush=True)

    def complete(d):
        return os.path.exists(f"{d}/trainer_state.json") and os.path.exists(f"{d}/optimizer.pt")

    def hub_checkpoint(repo):
        try:
            local = snapshot_download(repo, allow_patterns=["last-checkpoint/*"], local_dir=f"restore_{repo.split('/')[-1]}")
            if complete(f"{local}/last-checkpoint"):
                st = json.load(open(f"{local}/last-checkpoint/trainer_state.json"))["global_step"]
                print(f"resuming from {repo} last-checkpoint (step {st})", flush=True)
                return f"{local}/last-checkpoint"
        except Exception as e:
            print("no Hub checkpoint in", repo, type(e).__name__, flush=True)
        return None

    def hub_has_adapter(repo, dest):
        try:
            p = snapshot_download(repo, local_dir=dest)
            return os.path.exists(f"{p}/adapter_config.json")
        except Exception:
            return False

    def hub_args(repo):
        return dict(push_to_hub=True, hub_model_id=repo, hub_strategy="checkpoint", hub_private_repo=True,
                    save_strategy="steps", save_total_limit=1)

    lora = LoraConfig(r=T["lora_r"], lora_alpha=T["lora_alpha"], lora_dropout=T["lora_dropout"],
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                      task_type="CAUSAL_LM")

    # ---------------------------------------------------------------- another machine may be training
    import datetime as dt

    def last_push_minutes_ago(repo):
        try:
            when = api.list_repo_commits(repo)[0].created_at
            return (dt.datetime.now(dt.timezone.utc) - when).total_seconds() / 60
        except Exception:
            return None

    waited = 0
    while not hub_has_adapter(A2_HUB, "adapters/a2"):
        ages = [m for m in (last_push_minutes_ago(SFT_CKPT), last_push_minutes_ago(DPO_CKPT)) if m is not None]
        if not ages or min(ages) > 40 or waited > 6 * 60:
            break
        print(f"training is active on another machine (last checkpoint {min(ages):.0f} min ago); waiting for {A2_HUB}", flush=True)
        time.sleep(300)
        waited += 5
    if hub_has_adapter(A2_HUB, "adapters/a2"):
        # the training log belongs to the machine that trained; do not overwrite it here
        print(f"A2 adapter already on the Hub ({A2_HUB}); skipping training", flush=True)
        print("TRAINING DONE ->", f"https://huggingface.co/{A2_HUB}", "(trained elsewhere)", flush=True)
        return

    # ---------------------------------------------------------------- SFT
    from trl import SFTConfig, SFTTrainer
    if hub_has_adapter(A1_HUB, "adapters/a1"):
        print("SFT adapter already on the Hub; skipping SFT", flush=True)
    else:
        model = load_base()
        steps = math.ceil(len(sft_ds) / 8) * a.sft_epochs
        args = make_args(SFTConfig,
            output_dir="outputs/sft", num_train_epochs=T["epochs"], max_steps=steps, learning_rate=T["learning_rate"],
            per_device_train_batch_size=1, gradient_accumulation_steps=8, lr_scheduler_type="cosine",
            warmup_steps=math.ceil(0.03 * steps), logging_steps=10, save_steps=20, **hub_args(SFT_CKPT),
            fp16=True, bf16=False, gradient_checkpointing=True, max_length=T["max_seq_len"],
            completion_only_loss=True, seed=SEED, report_to="none")
        trainer = make_trainer(SFTTrainer, model=model, args=args, train_dataset=sft_ds,
                               processing_class=tok, peft_config=lora)
        lora_to_fp32(trainer.model)
        t0 = time.time()
        try:
            trainer.train(resume_from_checkpoint=hub_checkpoint(SFT_CKPT))
        finally:
            meta["sft_minutes"] = round(meta.get("sft_minutes", 0) + (time.time() - t0) / 60, 1)
            meta_path.write_text(json.dumps(meta, indent=2))
        trainer.model.save_pretrained("adapters/a1")
        tok.save_pretrained("adapters/a1")
        meta["sft_log"] = [h for h in trainer.state.log_history if "loss" in h]
        meta_path.write_text(json.dumps(meta, indent=2))
        api.create_repo(A1_HUB, private=True, exist_ok=True)
        api.upload_folder(folder_path="adapters/a1", repo_id=A1_HUB, commit_message="G19 SFT stage adapter")
        del trainer, model
        torch.cuda.empty_cache()

    # ---------------------------------------------------------------- DPO
    DPO_DOC_CHARS, DPO_MAX_LEN = 2400, 1024   # DPO on a 15 GB T4: shorter DOCUMENTS block (see DEVIATIONS.md)
    def shorten_prompt(prompt):
        out = []
        for m in prompt:
            if m["role"] == "user" and "DOCUMENTS:\n" in m["content"]:
                head, rest = m["content"].split("DOCUMENTS:\n", 1)
                docs, sep, tail = rest.partition("\n\nMEMORY:\n")
                m = dict(m, content=head + "DOCUMENTS:\n" + docs[:DPO_DOC_CHARS] + sep + tail)
            out.append(m)
        return out
    from trl import DPOConfig, DPOTrainer
    if hub_has_adapter(A2_HUB, "adapters/a2"):
        print("A2 adapter already on the Hub; skipping DPO", flush=True)
    else:
        base = load_base()
        model = PeftModel.from_pretrained(base, "adapters/a1", is_trainable=True)
        dpo_ds = Dataset.from_list([{"prompt": shorten_prompt(p["prompt"]), "chosen": p["chosen"], "rejected": p["rejected"]} for p in pairs]).shuffle(seed=SEED)
        dpo_ds = dpo_ds.select(range(min(a.dpo_pairs, len(dpo_ds))))
        print(len(dpo_ds), "of", len(pairs), "preference pairs used", flush=True)
        args = make_args(DPOConfig,
            output_dir="outputs/dpo", num_train_epochs=1, learning_rate=T["dpo_learning_rate"], beta=T["dpo_beta"],
            per_device_train_batch_size=1, gradient_accumulation_steps=8, logging_steps=5, save_steps=10,
            **hub_args(DPO_CKPT), fp16=True, bf16=False, gradient_checkpointing=True, max_length=DPO_MAX_LEN,
            max_prompt_length=DPO_MAX_LEN - 128, seed=SEED, report_to="none",
            use_logits_to_keep=True)   # logits only for the answer tokens: fits a 15 GB T4
        dpo = make_trainer(DPOTrainer, model=model, ref_model=None, args=args, train_dataset=dpo_ds, processing_class=tok)
        lora_to_fp32(dpo.model)
        t0 = time.time()
        try:
            dpo.train(resume_from_checkpoint=hub_checkpoint(DPO_CKPT))
        finally:
            meta["dpo_minutes"] = round(meta.get("dpo_minutes", 0) + (time.time() - t0) / 60, 1)
            meta_path.write_text(json.dumps(meta, indent=2))
        dpo.model.save_pretrained("adapters/a2")
        tok.save_pretrained("adapters/a2")
        meta["dpo_log"] = [h for h in dpo.state.log_history if "loss" in h or "rewards/margins" in h]
        api.create_repo(A2_HUB, private=False, exist_ok=True)
        api.upload_folder(folder_path="adapters/a2", repo_id=A2_HUB, commit_message="G19 A2 adapter (QLoRA SFT + DPO)")

    # ---------------------------------------------------------------- record
    meta["adapter_url"] = f"https://huggingface.co/{A2_HUB}"
    meta["gpu_hours"] = round((meta.get("sft_minutes", 0) + meta.get("dpo_minutes", 0)) / 60, 2)
    meta_path.write_text(json.dumps(meta, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for key, field, title, fn in (("sft_log", "loss", "SFT training loss", "sft_loss.png"),
                                  ("dpo_log", "rewards/margins", "DPO reward margin", "dpo_margin.png")):
        h = [x for x in meta.get(key, []) if field in x]
        if h:
            plt.figure(figsize=(6, 3.5))
            plt.plot([x["step"] for x in h], [x[field] for x in h])
            plt.xlabel("step"); plt.ylabel(field); plt.title(title)
            plt.savefig(f"report/figures/{fn}", dpi=150, bbox_inches="tight"); plt.close()
    print("TRAINING DONE ->", meta["adapter_url"], "| GPU-hours", meta["gpu_hours"], flush=True)


if __name__ == "__main__":
    main()
