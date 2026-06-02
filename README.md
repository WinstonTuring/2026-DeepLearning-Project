# 2026 深度学习基础大作业

基于 GRU 的 A 股截面选股 + 模拟交易。默认 **22 维扩展特征**（OHLCV + 技术指标 + 基本面 + 资金流 + 截面排位）；旧版 12 维模型用 `--feature-profile legacy`。

## 环境

```bash
cd 大作业
pip install -r requirements.txt
```

## 一、训练模型（只需做一次）

### 1. 选模型（验证集 IC 最高）

```bash
python -u -m src.train --epochs 25 --batch-size 1024 --lr 3e-3 --patience 8
# 若沿用旧 12 维 checkpoint：加 --feature-profile legacy
```

输出：`outputs/best_model.pt`（按 **2025 验证集 IC** 保存）

### 2. 部署模型（6 月比赛用，推荐）

在 `best_model.pt` 基础上，用 **2019~最新数据** 再训练：

```bash
python -u -m src.train --deploy --epochs 15 --batch-size 1024 --lr 1e-3 --patience 5
```

输出：`outputs/deploy_model.pt`（**6 月 1 日起用这个**）

---

## 二、赛前必做：检验性能

```bash
# 1. 指标自检（默认 best_model，2025 样本外 IC）
python -u -m src.verify
# 可选：对比 deploy（含泄露，勿写入报告主表）
python -u -m src.verify --also-deploy

# 2. 2025 策略回测（默认 best_model + 现实约束，用于实验报告）
python -u -m src.backtest --plot
# 旧版理想化回测对比：python -u -m src.backtest --simple --plot

# 3. 试跑预测 + 调仓单（默认 deploy_model，比赛用）
python -u -m src.predict --top-k 10
python -u -m src.trade_plan
```

**合格参考：** `best_model` 在 2025 上 IC > 0.02，pred_std > 1e-4，回测能跑通。

> **勿用 `deploy_model` 做 2025 回测写报告**：deploy 训练含 2025 全年，回测会严重偏高。  
> 若需对比：`python -u -m src.backtest --checkpoint outputs/deploy_model.pt`（仅作参考）。

---

## 三、比赛期间每日流程（6/1–6/12）

每个交易日 **盘后**（云盘数据更新后）：

```bash
# 1. 同步最新 A股数据/daily/ 到本地

# 2. 出分（默认最新交易日）
python -u -m src.predict

# 3. 生成买卖清单（首次无持仓不加 --holdings）
python -u -m src.trade_plan

# 次日 9:30–15:00 在同花顺「深度学习基础-2026」模拟盘下单
```

**已有持仓时：**

```bash
# holdings.json 内容为 ["600132.SH", "600332.SH", ...]
python -u -m src.trade_plan --holdings outputs/holdings.json
```

**策略参数（默认）：** 持仓 10 只，每天换 2 只，尽量满仓。

---

## 四、目录说明

```text
outputs/
  best_model.pt       # 验证集最优
  deploy_model.pt     # 比赛部署模型 ★
  train_history.json
  predictions.csv     # 最新一日全市场分数
  trade_plan.json     # 调仓建议
  backtest_curve.csv
  backtest_metrics.json
src/
  model.py      # GRU（hidden=128）
  train.py      # 训练 + --deploy
  predict.py    # 推理
  backtest.py        # 回测（默认现实约束）
  backtest_engine.py # 手续费/滑点/涨跌停/T+1/100股
  features.py        # 12维 legacy / 22维 extended
  trade_plan.py # 调仓单
  verify.py     # 赛前检查
```

## 五、同花顺模拟盘

- 大赛名称：**深度学习基础-2026**，验证答案 **USTC**
- 时间：**2026-06-01 ~ 06-12**
- 要求：**每日满仓**，T+1

## 数据

`A股数据/` 从科大云盘同步；大文件未纳入 Git。
