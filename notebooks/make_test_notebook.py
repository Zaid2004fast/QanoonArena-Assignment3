"""Writes notebooks/run_test.ipynb (the secret-test worker notebook). Run: python notebooks/make_test_notebook.py"""
import json
from pathlib import Path

md0 = """# G19 secret test: worker notebook

Any Google account can run this; every copy picks up secret-test runs that nobody else has taken
(`scripts/test_worker.py`, claims on the `test-claims` branch) and pushes each finished run to GitHub.

1. Runtime > Change runtime type > **T4 GPU**.
2. Key icon (left bar) > secret **GITHUB_TOKEN** (classic token, `repo` scope), *Notebook access* ON.
3. Change `WORKER` below to your own name (e.g. `zaid1`), then **Runtime > Run all**. Keep the tab open.
"""

cell1 = """# ---- settings ----------------------------------------------------------------------------
WORKER   = "hassan1"          # <-- CHANGE: a different name on every account (zaid1, saud1, ...)
PARALLEL = 3                  # runs at the same time on this GPU (the 4-bit model needs ~3 GB each)
GIT_NAME, GIT_EMAIL = "Syed Muhammad Hassan", "syedmuhammadhassan884@gmail.com"
ADAPTER_PATH = "SyedMuhammadHassan/qanoonarena-G19-A2"
REPO_URL = "https://github.com/Zaid2004fast/QanoonArena-Assignment3.git"
# -------------------------------------------------------------------------------------------
import os, subprocess, glob, shutil
from google.colab import userdata
TOKEN = userdata.get("GITHUB_TOKEN")
AUTH_URL = REPO_URL.replace("https://", f"https://x-access-token:{TOKEN}@")
if not os.path.exists("/content/qanoonarena"):
    subprocess.run(["git", "clone", "-q", AUTH_URL, "/content/qanoonarena"], check=True)
os.chdir("/content/qanoonarena")
subprocess.run(["git", "pull", "-q"], check=False)
subprocess.run(["git", "config", "user.name", GIT_NAME], check=True)
subprocess.run(["git", "config", "user.email", GIT_EMAIL], check=True)
for f in glob.glob("course_data/corpus/*.jsonl"):
    shutil.copy(f, "harness/corpus/")
assert len(glob.glob("harness/corpus/*.jsonl")) == 2, "corpus missing"
assert os.path.exists("course_data/secret_test_questions.jsonl"), "secret test file missing"
!pip install -q -r requirements.txt
import torch; assert torch.cuda.is_available(), "Runtime > Change runtime type > T4 GPU"
print("GPU:", torch.cuda.get_device_name(0))
"""

cell2 = """# Runs until no secret-test run is left to take; prints progress every minute.
!python scripts/test_worker.py --adapter-path {ADAPTER_PATH} --parallel {PARALLEL} --worker {WORKER}
"""

nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {"colab": {"provenance": [], "gpuType": "T4"}, "accelerator": "GPU",
                 "kernelspec": {"name": "python3", "display_name": "Python 3"}},
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": md0.splitlines(True)},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell1.splitlines(True)},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell2.splitlines(True)},
    ],
}
out = Path(__file__).parent
for name, worker in (("run_test", None), ("run_test_w1", "acc816"), ("run_test_w2", "accuni"),
                     ("run_test_w3", "accadv"), ("run_test_w4", "acc884"), ("run_test_zaid1", "zaid1"),
                     ("run_test_zaid2", "zaid2"), ("run_test_saud1", "saud1"), ("run_test_saud2", "saud2")):
    c = json.loads(json.dumps(nb))
    if worker:
        src = "".join(c["cells"][1]["source"]).replace('WORKER   = "hassan1"          # <-- CHANGE: a different name on every account (zaid1, saud1, ...)',
                                                         f'WORKER   = "{worker}"          # preset for this account')
        c["cells"][1]["source"] = src.splitlines(True)
    (out / f"{name}.ipynb").write_text(json.dumps(c, indent=1), encoding="utf-8")
print("written")
