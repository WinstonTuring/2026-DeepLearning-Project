#!/usr/bin/env bash
# 完整训练流程：best_model（选 IC）→ deploy_model（比赛部署）
set -euo pipefail
cd "$(dirname "$0")/.."

DEVICE="${DEVICE:-$(python -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')}"
echo "使用设备: $DEVICE"

echo "=== [1/2] 训练 best_model（2019-2024 训，2025 验证，按 IC 保存）==="
python -u -m src.train \
  --model tmpc \
  --epochs 25 \
  --batch-size 1024 \
  --lr 3e-3 \
  --patience 8 \
  --hidden 128 \
  --feature-profile extended \
  --device "$DEVICE"

echo "=== [2/2] 训练 deploy_model（全量数据，比赛部署）==="
python -u -m src.train \
  --model tmpc \
  --deploy \
  --epochs 15 \
  --batch-size 1024 \
  --lr 1e-3 \
  --patience 5 \
  --hidden 128 \
  --feature-profile extended \
  --device "$DEVICE"

echo "=== 验证特征维度一致性 ==="
python -u -c "
from src.config import DEFAULT_NUM_FEATURES
print(f'特征数: {DEFAULT_NUM_FEATURES}')
import torch
ckpt_best = torch.load('outputs/best_model.pt', map_location='cpu', weights_only=False)
ckpt_deploy = torch.load('outputs/deploy_model.pt', map_location='cpu', weights_only=False)
assert ckpt_best['config'].get('n_features') == DEFAULT_NUM_FEATURES
assert ckpt_deploy['config'].get('n_features') == DEFAULT_NUM_FEATURES
print('特征维度一致 ✓')
"

echo "=== 赛前检查（报告用 best_model）==="
python -u -m src.verify --also-deploy
python -u -m src.backtest --plot
python -u -m src.predict
python -u -m src.trade_plan

echo "完成。比赛每日只需: python -u -m src.predict && python -u -m src.trade_plan --full-position"