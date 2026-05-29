#!/usr/bin/env bash
# 训练 MLP 基线模型（用于报告对比）
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== 训练 MLP 基线模型 ==="
python -u -m src.train \
  --model mlp \
  --epochs 25 \
  --hidden 128 \
  --batch-size 1024 \
  --lr 3e-3 \
  --patience 8 \
  --output-dir outputs/mlp_baseline

echo "=== MLP 基线回测 ==="
python -u -m src.backtest --checkpoint outputs/mlp_baseline/best_model.pt --plot

echo "完成。对比 GRU 与 MLP 的回测指标。"