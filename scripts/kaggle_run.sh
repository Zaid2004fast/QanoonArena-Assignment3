#!/usr/bin/env bash
# The whole GPU part of G19 Step 3 + Step 5 in one Kaggle job (GPU T4 x2), from the repo root:
#   1. train A2 on GPU 0 (training/train_a2.py), push the training log;
#   2. evaluate V3 M0+A2 and V4 M3+A2 on the practice set, 3 seeds, plus the memory ablation,
#      split over the two GPUs; push results after each part;
#   3. push this machine's trace bundle.
# Needs HF_TOKEN and GITHUB_TOKEN in the environment; git remote already authenticated.
set -u
GROUP=G19; HF_USER=$(python -c "from huggingface_hub import HfApi; print(HfApi().whoami()['name'])")
ADAPTER="$HF_USER/qanoonarena-$GROUP-A2"
mkdir -p logs

push () {   # git add <paths...> then commit+push with retries (another job may have pushed)
  local msg=$1; shift
  git add -A "$@" 2>/dev/null; git add -f submission/*.jsonl.gz 2>/dev/null
  git commit -q -m "$msg" || { echo "nothing to commit: $msg"; return 0; }
  for i in 1 2 3; do git pull -q --rebase origin main && git push -q origin HEAD:main && { echo "pushed: $msg"; return 0; }; sleep 5; done
  echo "PUSH FAILED: $msg"
}

echo "=== training $(date)"
CUDA_VISIBLE_DEVICES=0 python training/train_a2.py --sft-epochs 1 --dpo-pairs 400 2>&1 | tee logs/train.log | grep -E --line-buffered "TRAINING DONE|resuming|skipping|Error|error:|Traceback|loss|it/s|s/it" | tail -n 200
push "Add $GROUP A2 training log and curves (Kaggle)" results/training report/figures
grep -q "TRAINING DONE" logs/train.log || { echo "training did not finish; see logs/train.log"; tail -50 logs/train.log; exit 1; }

echo "=== evaluation $(date)"
# Another machine (Colab) may be running the same evaluations from the other end (seed 13 first),
# so refresh the results from GitHub before every run; finished runs are skipped by the runner.
sync_results () { for i in 1 2 3; do git fetch -q origin main 2>/dev/null && git checkout -q origin/main -- results 2>/dev/null && return 0; sleep $((RANDOM % 5 + 1)); done; }
run () { sync_results; python scripts/run_experiments.py --group $GROUP --memory M3 --adapter A2 --adapter-path "$ADAPTER" --split dev "$@"
         push "Add $GROUP Kaggle results ($*)" results; }
( export CUDA_VISIBLE_DEVICES=0
  run --configs M0+A2,M3+A2 --seeds 2026
  run --configs M0+A2,M3+A2 --seeds 42
  run --configs M0+A2,M3+A2 --seeds 13 ) > logs/gpu0.log 2>&1 &
( sleep 20; export CUDA_VISIBLE_DEVICES=1
  run --ablation
  run --configs M3+A2,M0+A2 --seeds 42
  run --configs M3+A2,M0+A2 --seeds 13 ) > logs/gpu1.log 2>&1 &
wait
grep -h -E "failed runs|complete" logs/gpu0.log logs/gpu1.log
push "Add $GROUP dev results for M0+A2 and M3+A2 (3 seeds) and the memory ablation" results

echo "=== traces $(date)"
python -m harness.trace_export --group $GROUP && mv submission/${GROUP}_traces.jsonl.gz submission/${GROUP}_traces_kaggle.jsonl.gz
python -m harness.trace_export --group ${GROUP}abl256 || true
python -m harness.trace_export --group ${GROUP}ablnolaw || true
push "Add $GROUP trace bundle (Kaggle)" submission
echo "=== all done $(date)"
