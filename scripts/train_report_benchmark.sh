#!/usr/bin/env bash
# 实验报告：训≤2023 / 验证2024 / 测试2025，六模型对比
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck source=/dev/null
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck source=/dev/null
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
fi
conda activate dl

DEVICE="${DEVICE:-$(python -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')}"
LOG_DIR="logs/report_benchmark"
mkdir -p "$LOG_DIR" outputs/report

COMMON=(
  --report-split
  --feature-profile extended
  --epochs 25
  --patience 8
  --hidden 128
  --device "$DEVICE"
)

train_one() {
  local model=$1
  local extra=("${@:2}")
  echo ""
  echo "========== 报告训练 $model -> outputs/report/${model}/best_model.pt =========="
  python -u -m src.train \
    --model "$model" \
    --output-dir "outputs/report/${model}" \
    "${COMMON[@]}" \
    "${extra[@]}" \
    2>&1 | tee "$LOG_DIR/${model}.log"
}

# 默认参数；GRU 单独调参
train_one gru --batch-size 2048 --lr 1e-2 --no-amp
train_one mlp  --batch-size 1024 --lr 3e-3
train_one tmpc --batch-size 1024 --lr 3e-3
train_one csr  --batch-size 1024 --lr 3e-3
train_one adv  --batch-size 1024 --lr 3e-3
train_one tfr  --batch-size 1024 --lr 3e-3

echo ""
echo "========== 2025 测试集对比 =========="
python -u -m src.compare_models --models-root outputs/report --skip-missing --score-weight --max-per-industry 2

echo ""
echo "完成。报告用表格: outputs/model_comparison.md"
