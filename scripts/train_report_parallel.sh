#!/usr/bin/env bash
# 四卡并行训练报告用六模型（训≤2023 / 验证2024）
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

# 用 conda env 的完整 python 路径，避免 nohup 子进程丢失 activate
PYTHON=~/miniconda3/envs/dl/bin/python

LOG_DIR="logs/report_benchmark"
mkdir -p "$LOG_DIR" outputs/report

train_bg() {
  local gpu=$1 model=$2
  shift 2
  CUDA_VISIBLE_DEVICES=$gpu nohup $PYTHON -u -m src.train \
    --model "$model" \
    --output-dir "outputs/report/${model}" \
    --report-split \
    --feature-profile extended \
    --epochs 25 --patience 8 --hidden 128 \
    --device cuda \
    "$@" \
    > "$LOG_DIR/${model}.log" 2>&1 &
  echo "GPU${gpu} ${model} PID=$!"
}

train_bg 0 gru --batch-size 2048 --lr 1e-2 --no-amp
train_bg 1 mlp  --batch-size 1024 --lr 3e-3
train_bg 2 tmpc --batch-size 1024 --lr 3e-3
train_bg 3 csr  --batch-size 1024 --lr 3e-3

echo "等待 gru/mlp/tmpc/csr ..."
wait

train_bg 1 adv --batch-size 1024 --lr 3e-3
train_bg 2 tfr --batch-size 1024 --lr 3e-3
echo "等待 adv/tfr ..."
wait

echo "========== 2025 测试集对比 =========="
$PYTHON -u -m src.compare_models --models-root outputs/report --skip-missing --score-weight --max-per-industry 2

echo "完成: outputs/model_comparison.md"
