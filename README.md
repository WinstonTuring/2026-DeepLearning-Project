# 2026 深度学习基础大作业

多模型 A 股截面选股 + 模拟交易（同花顺比赛）。

## 环境

```bash
conda activate dl
pip install -r requirements.txt
```

## 比赛每日流程（6/1–6/12）

```bash
# 1. 拉取最新数据（远程仓库已更新）
git fetch origin && git checkout origin/main -- "A股数据/"

# 2. 出分（三模型集成：MLP + CSR + TMPc）
python -u -m src.predict \
  --checkpoint outputs/mlp/deploy_model.pt outputs/csr/deploy_model.pt outputs/tmpc/deploy_model.pt

# 3. 生成调仓单（行业分散 + 分数加权）
python -u -m src.trade_plan \
  --holdings outputs/holdings.json \
  --n-hold 15 --k-trade 5 --max-per-industry 2 \
  --full-position --score-weight

# 4. 执行完调仓后，更新持仓
python -u -m src.update_holdings
```

次日 9:30–15:00 在同花顺「深度学习基础-2026」模拟盘下单。

## 实验报告

```bash
# 训练 6 模型（四卡并行，训 2019-2023，验 2024）
bash scripts/train_report_parallel.sh

# 测试集对比（2025 样本外，行业分散 + 分数加权回测）
python -u -m src.compare_models --models-root outputs/report \
  --skip-missing --score-weight --max-per-industry 2
```

## 目录结构

```
src/
  model.py           # 模型定义（GRU/MLP/TMPc/CSR/ADV/TFR）
  train.py           # 训练（--deploy / --report-split）
  predict.py         # 推理（支持多模型集成）
  trade_plan.py      # 调仓（行业分散 + 分数加权）
  backtest_engine.py # 回测引擎（手续费/滑点/T+1/涨跌停）
  features.py        # 特征工程（35 维 extended）
  compare_models.py  # 多模型对比
scripts/
  train_report_parallel.sh  # 四卡并行训练
  train_report_benchmark.sh # 串行训练（备选）
outputs/
  mlp/   csr/   tmpc/   # 比赛部署模型 ★
  report/               # 实验报告模型
  buy/                  # 每日交易记录
  holdings.json         # 当前持仓
A股数据/                # 从科大云盘同步
```

## 比赛信息

- 大赛：**深度学习基础-2026**，验证答案 **USTC**
- 时间：2026-06-01 ~ 06-12
- 要求：每日满仓，T+1
