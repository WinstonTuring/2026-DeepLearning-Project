# 模型对比（2025 测试集，样本外）

划分：训练 20190101~20231231 | 验证 2024 | 测试 20250101~20251231
指标：IC/ICIR + 现实约束回测（手续费/滑点/T+1/100股）。
沪深300同期累计收益：**21.19%**

               label model                                                                         checkpoint checkpoint_name feature_profile  n_features  window   ic_mean      icir  rank_ic_mean     pred_std  n_test_days  total_return  annualized_return  sharpe_ratio  max_drawdown  final_equity  backtest_n_days backtest_mode
                 GRU   gru  /raid/home/duws/ML-QEM/2026-DeepLearning-Project/outputs/report/gru/best_model.pt   best_model.pt        extended          35      60  0.024940  0.307320      0.040482 8.796789e-02        242.0     -0.912949          -0.922128     -6.019573     -0.917114  8.488132e+04              242     realistic
           WindowMLP   mlp  /raid/home/duws/ML-QEM/2026-DeepLearning-Project/outputs/report/mlp/best_model.pt   best_model.pt        extended          35      60  0.011457  0.198955      0.013550 8.962371e-02        242.0     -0.541350          -0.557381     -0.138122     -0.673571  4.535956e+05              242     realistic
            TempConv  tmpc /raid/home/duws/ML-QEM/2026-DeepLearning-Project/outputs/report/tmpc/best_model.pt   best_model.pt        extended          35      60  0.010604  0.150345      0.025604 2.641949e-02        242.0      0.172588           0.181140      0.735789     -0.195390  1.132265e+06              242     realistic
CrossSectionalRanker   csr  /raid/home/duws/ML-QEM/2026-DeepLearning-Project/outputs/report/csr/best_model.pt   best_model.pt        extended          35      60  0.004948  0.058702      0.035778 1.065993e-02        242.0      0.170546           0.178990      0.704078     -0.248672  1.123973e+06              242     realistic
      AdvancedRanker   adv  /raid/home/duws/ML-QEM/2026-DeepLearning-Project/outputs/report/adv/best_model.pt   best_model.pt        extended          35      60  0.020372  0.247253      0.028557 8.333709e-02        242.0     -0.631612          -0.648026     -2.440338     -0.640803  3.517470e+05              242     realistic
TemporalFusionRanker   tfr  /raid/home/duws/ML-QEM/2026-DeepLearning-Project/outputs/report/tfr/best_model.pt   best_model.pt        extended          35      60 -0.000771 -0.016685     -0.000727 1.419582e-07        242.0     -0.016878          -0.017642      0.055013     -0.170520  9.250523e+05              242     realistic

完整数值：`model_comparison.csv`、`model_comparison.json`