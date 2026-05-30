#!/usr/bin/env bash
# 依次训练 6 种模型，各自保存到 outputs/<model>/best_model.pt
set -euo pipefail
cd "$(dirname "$0")/.."

DEVICE="${DEVICE:-$(python -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')}"
echo "使用设备: $DEVICE"

COMMON=(
  --epochs 25
  --batch-size 1024
  --lr 3e-3
  --patience 8
  --hidden 128 
  --feature-profile extended
  --device "$DEVICE"
)

MODELS=(gru mlp tmpc csr adv tfr)

for model in "${MODELS[@]}"; do
  echo ""
  echo "========== 训练 $model -> outputs/${model}/best_model.pt =========="
  python -u -m src.train \
    --model "$model" \
    --output-dir "outputs/${model}" \
    "${COMMON[@]}"
done

echo ""
echo "全部完成。各模型路径："
for model in "${MODELS[@]}"; do
  echo "  outputs/${model}/best_model.pt"
done
