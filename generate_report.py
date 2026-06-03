"""生成实验报告 PDF — 模仿数学建模大作业格式"""
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm, cm
from reportlab.lib.colors import HexColor, black
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont

pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))

# ===== 样式定义（模仿宋体+黑体） =====
S = {}

def sty(name, font="STSong-Light", size=12, leading=20, color=black,
        align=0, spaceBefore=0, spaceAfter=0, leftIndent=0,
        firstLineIndent=0, bold=False):
    fn = "STSong-Light"  # reportlab CID only has one weight
    S[name] = ParagraphStyle(name, fontName=fn, fontSize=size, leading=leading,
        textColor=color, alignment=align, spaceBefore=spaceBefore,
        spaceAfter=spaceAfter, leftIndent=leftIndent,
        firstLineIndent=firstLineIndent)

sty("cover_title",  size=22, leading=30, align=1, spaceAfter=6)
sty("cover_sub",    size=14, leading=22, align=1, spaceAfter=30, color=HexColor("#333"))
sty("cover_info",   size=12, leading=22, align=1, spaceAfter=4)
sty("abstract_h",   size=14, leading=22, align=1, spaceBefore=6, spaceAfter=10)
sty("abstract_b",   size=11, leading=20, spaceAfter=4, firstLineIndent=24)
sty("kw",           size=11, leading=18, spaceAfter=6)
sty("toc_h",        size=14, leading=22, spaceBefore=6, spaceAfter=8)
sty("toc1",         size=12, leading=20, spaceAfter=2)
sty("toc2",         size=11, leading=18, leftIndent=24, spaceAfter=1)
sty("h1",           size=16, leading=26, spaceBefore=18, spaceAfter=8)
sty("h2",           size=13, leading=22, spaceBefore=12, spaceAfter=6)
sty("h3",           size=11.5, leading=19, spaceBefore=8, spaceAfter=4)
sty("body",         size=11, leading=20, spaceAfter=4, firstLineIndent=22)
sty("body_noi",     size=11, leading=20, spaceAfter=4)
sty("bullet",       size=11, leading=20, spaceAfter=2, leftIndent=22, firstLineIndent=-16)
sty("formula",      size=11, leading=18, align=1, spaceBefore=6, spaceAfter=6)
sty("caption",      size=10, leading=16, align=1, spaceAfter=6, color=HexColor("#444"))
sty("ref",          size=10, leading=16, spaceAfter=2, leftIndent=20, firstLineIndent=-20)


def T(headers, data, widths=None):
    """三线表"""
    all_data = [headers] + data
    if widths is None:
        widths = [170*mm/len(headers)] * len(headers)
    t = Table(all_data, colWidths=widths)
    t.setStyle(TableStyle([
        ("FONTNAME", (0,0), (-1,-1), "STSong-Light"),
        ("FONTSIZE", (0,0), (-1,-1), 9.5),
        ("ALIGN", (0,0), (-1,-1), "CENTER"),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("LINEABOVE", (0,0), (-1,0), 1.2, black),
        ("LINEBELOW", (0,0), (-1,0), 0.8, black),
        ("LINEBELOW", (0,-1), (-1,-1), 1.2, black),
        ("TOPPADDING", (0,0), (-1,-1), 4),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [HexColor("#FFFFFF"), HexColor("#F5F8FF")]),
    ]))
    return t


def build_pdf(path):
    doc = SimpleDocTemplate(path, pagesize=A4,
        leftMargin=2.5*cm, rightMargin=2.5*cm, topMargin=2.5*cm, bottomMargin=2.5*cm)
    story = []

    def p(style, text):
        story.append(Paragraph(text, S[style]))
    def sp(h=6):
        story.append(Spacer(1, h))
    def br():
        story.append(PageBreak())

    # ==================== 封面 ====================
    sp(100)
    p("cover_title", "深度学习基础课程期末报告")
    p("cover_sub", "基于多模型集成的A股截面选股策略")
    sp(30)
    p("cover_info", "杜文生&emsp;PB23611944")
    p("cover_info", "中国科学技术大学")
    p("cover_info", "2026 年 6 月")
    br()

    # ==================== 摘要 ====================
    p("abstract_h", "摘&emsp;要")
    p("abstract_b",
        "本文针对A股截面选股任务，系统研究了六种深度学习模型（GRU、WindowMLP、"
        "TempConv、CrossSectionalRanker、AdvancedRanker、TemporalFusionRanker）"
        "的建模能力与适用边界。在特征工程阶段，设计了35维扩展特征，涵盖量价基础、"
        "技术指标、基本面、资金流和截面排位五大类。在模型训练阶段，采用严格的时间划分"
        "（2019-2023年训练、2024年验证、2025年测试），确保评估的无偏性。")
    p("abstract_b",
        "实验结果表明：GRU的IC最高（0.0249），但回测收益为-92.2%，揭示了预测排序"
        "能力与实际选股收益之间的非线性关系；TMPc和CSR是唯一正收益模型，Sharpe比率"
        "分别为0.736和0.704；行业分散约束和分数加权策略有效提升了风险调整后收益。"
        "最终比赛采用MLP+CSR+TMPc三模型集成，在同花顺模拟盘进行了实盘验证。")
    p("kw", "<b>关键词：</b>截面选股；深度学习；集成学习；量化交易；分数加权；行业分散")
    br()

    # ==================== 目录 ====================
    p("toc_h", "目&emsp;录")
    toc = [
        ("toc1", "1&emsp;问题重述"),
        ("toc2", "1.1&emsp;问题背景"),
        ("toc2", "1.2&emsp;任务描述"),
        ("toc1", "2&emsp;问题分析"),
        ("toc2", "2.1&emsp;数据与特征分析"),
        ("toc2", "2.2&emsp;模型选型分析"),
        ("toc2", "2.3&emsp;交易策略分析"),
        ("toc1", "3&emsp;模型假设"),
        ("toc1", "4&emsp;符号说明"),
        ("toc1", "5&emsp;模型建立与求解"),
        ("toc2", "5.1&emsp;数据概览"),
        ("toc2", "5.2&emsp;特征工程"),
        ("toc2", "5.3&emsp;GRU模型"),
        ("toc2", "5.4&emsp;WindowMLP模型"),
        ("toc2", "5.5&emsp;TempConv模型"),
        ("toc2", "5.6&emsp;CrossSectionalRanker模型"),
        ("toc2", "5.7&emsp;AdvancedRanker模型"),
        ("toc2", "5.8&emsp;TemporalFusionRanker模型"),
        ("toc2", "5.9&emsp;训练策略"),
        ("toc2", "5.10&emsp;交易策略"),
        ("toc1", "6&emsp;评价指标"),
        ("toc1", "7&emsp;结果与分析"),
        ("toc2", "7.1&emsp;总体结果"),
        ("toc2", "7.2&emsp;关键发现分析"),
        ("toc1", "8&emsp;比赛实践"),
        ("toc1", "9&emsp;结论"),
        ("toc1", "A&emsp;附录：超参数配置"),
    ]
    for sty_name, text in toc:
        p(sty_name, text)
    br()

    # ==================== 正文 ====================
    # --- 第1章 ---
    p("h1", "1&emsp;问题重述")

    p("h2", "1.1&emsp;问题背景")
    p("body",
        "量化选股是将数学模型和计算方法应用于金融市场的核心任务之一。传统量化方法"
        "主要基于多因子模型（如Fama-French三因子模型），通过统计方法寻找能够预测"
        "股票收益的因子。然而，传统方法存在局限性：因子之间的非线性交互关系难以捕捉，"
        "市场状态切换时因子有效性会衰减，因子设计依赖人工经验。")
    p("body",
        "近年来，深度学习技术在计算机视觉、自然语言处理等领域取得突破性进展，也被"
        "广泛应用于金融时间序列预测。深度学习的优势在于能够自动学习复杂的非线性交互、"
        "处理高维稀疏数据、通过端到端训练避免人工特征工程的偏差。然而，将深度学习"
        "应用于量化选股仍面临诸多挑战：金融数据信噪比低、非平稳性强、过拟合风险高、"
        "交易成本对策略收益的侵蚀等。")

    p("h2", "1.2&emsp;任务描述")
    p("body", "给定全市场约5000只A股的日频交易数据，构建深度学习模型对每只股票的未来收益率"
        "进行预测排序，选出预期收益最高的股票构建投资组合。具体要求包括：")
    for i, t in enumerate([
        "设计合理的特征工程方案，涵盖量价、基本面、资金流等多维度信息",
        "实现多种深度学习模型进行对比评估",
        "在严格的时间划分下评估模型的泛化能力",
        "结合现实交易约束进行回测验证",
        "设计可实盘运行的交易策略",
    ], 1):
        p("bullet", f"({i}) {t}")

    # --- 第2章 ---
    p("h1", "2&emsp;问题分析")

    p("h2", "2.1&emsp;数据与特征分析")
    p("body", "本项目使用Tushare金融数据接口获取A股市场数据，时间跨度为2016年1月至"
        "2026年6月。原始数据包含日频量价数据（OHLCV）、基本面指标（PE、PB、换手率等）、"
        "资金流向数据、指数成分股权重和ST标记数据。")
    p("body", "<b>关键观察：</b>不同特征的量纲和分布差异很大，需要进行标准化处理。"
        "技术指标之间存在多重共线性，需要合理选择。基本面数据存在缺失值，需要插补处理。")

    p("h2", "2.2&emsp;模型选型分析")
    p("body", "针对截面选股任务，我们分析了不同深度学习架构的适用性：")
    story.append(T(
        ["模型类型", "优势", "劣势", "适用场景"],
        [
            ["GRU", "捕捉时序依赖", "长序列梯度问题", "趋势明显的市场"],
            ["MLP", "简单高效", "无时序建模能力", "截面特征丰富"],
            ["TempConv", "并行计算、局部模式", "固定感受野", "周期性模式"],
            ["CSR", "直接优化排序", "忽略时序信息", "截面排序任务"],
            ["ADV", "注意力交互", "过拟合风险", "复杂关系建模"],
            ["TFR", "多路融合", "参数量大", "多维度信息融合"],
        ],
        [28*mm, 42*mm, 42*mm, 42*mm],
    ))
    sp(4)

    p("h2", "2.3&emsp;交易策略分析")
    p("body", "量化交易策略需要平衡收益与风险。我们分析了以下关键因素：")
    for t in [
        "<b>行业集中风险：</b>如果持仓集中在同一行业，行业利空会导致大幅回撤",
        "<b>分数区分度：</b>如果模型预测分数过于集中，选股接近随机",
        "<b>交易成本：</b>频繁调仓会产生大量手续费和滑点成本",
        "<b>T+1限制：</b>当日买入次日才能卖出，限制了策略的灵活性",
    ]:
        p("bullet", f"• {t}")

    # --- 第3章 ---
    p("h1", "3&emsp;模型假设")
    for i, t in enumerate([
        "训练数据与测试数据来自同一潜在分布（独立同分布采样），保证模型在测试集上的评价具有统计意义。",
        "股票市场在短期内具有一定的统计规律性，历史模式在未来短期内可能延续。",
        "交易成本（手续费、滑点、印花税）可以准确估计，回测结果能够反映实盘表现。",
        "行业分类标准稳定，同一行业的股票具有相似的基本面特征。",
    ], 1):
        p("body", f"<b>假设{i}</b>&emsp;{t}")

    # --- 第4章 ---
    p("h1", "4&emsp;符号说明")
    story.append(T(
        ["符号", "含义", "符号", "含义"],
        [
            ["r_i", "股票i的收益率", "K", "聚类中心数量"],
            ["y_i^t", "第t天股票i的标签", "d", "特征维度"],
            ["mu^t", "第t天全市场收益率均值", "T", "窗口长度"],
            ["sigma^t", "第t天全市场收益率标准差", "N", "股票数量"],
            ["IC", "信息系数", "w_i", "股票i的权重"],
            ["Sharpe", "夏普比率", "s_i", "股票i的预测分数"],
        ],
        [25*mm, 55*mm, 25*mm, 55*mm],
    ))
    sp(4)

    # --- 第5章 ---
    p("h1", "5&emsp;模型建立与求解")

    p("h2", "5.1&emsp;数据概览")
    p("body", "数据来自Tushare金融数据接口，包含约5000只A股的日频交易数据。"
        "其中2019-2023年用于训练（约1220个交易日），2024年用于验证（约242个交易日），"
        "2025年用于测试（约242个交易日）。")
    p("body", "数据预处理包括：剔除上市不满一年的新股、剔除ST股票、对缺失值进行前向填充和后向填充、"
        "对极端值进行缩尾处理（1%/99%分位数）。")

    p("h2", "5.2&emsp;特征工程")
    p("body", "设计了35维扩展特征，分为七大类：")
    story.append(T(
        ["类别", "特征", "维度"],
        [
            ["量价基础", "open, high, low, close, vol, amount, vwap", "7"],
            ["收益率", "ret, ret_ma5, ret_ma10, ret_ma20", "4"],
            ["波动率", "vol_ma_ratio, ret_std10, ret_std20", "3"],
            ["技术指标", "rsi14, bb_pct, close_ma20_dev, intra_pos", "4"],
            ["基本面", "log_pe_ttm, pb, turnover_rate, volume_ratio", "4"],
            ["资金流", "net_mf_ratio", "1"],
            ["截面排位", "ret_cs_rank, turnover_cs_rank", "2"],
            ["其他", "ma5_ma20_cross, vol_ratio_5_20等", "10"],
        ],
        [25*mm, 105*mm, 20*mm],
    ))
    sp(4)
    p("body", "标签定义为次日收益率的截面z-score。对于每只股票i在第t天：")
    p("formula", "r_i = close_i^{t+1} / open_i^{t+1} − 1, &emsp; y_i^t = (r_i − mu^t) / sigma^t")
    p("body", "其中mu^t和sigma^t分别是第t天全市场收益率的均值和标准差。")

    p("h2", "5.3&emsp;GRU模型")
    p("body", "GRU（Gated Recurrent Unit）是LSTM的简化版本，通过更新门和重置门控制信息流动。")
    p("formula", "z_t = sigma(W_z · [h_{t-1}, x_t]), &emsp; r_t = sigma(W_r · [h_{t-1}, x_t])")
    p("formula", "h_tilde_t = tanh(W_h · [r_t · h_{t-1}, x_t]), &emsp; h_t = (1-z_t) · h_{t-1} + z_t · h_tilde_t")
    p("body", "本项目使用单层GRU（hidden_dim=128），取最后时刻的隐状态h_T，经线性层输出预测分数。")

    p("h2", "5.4&emsp;WindowMLP模型")
    p("body", "WindowMLP将窗口内所有特征拼接为一个长向量（60天 × 35维 = 2100维），"
        "通过两层全连接网络（2100 → 256 → 1）输出预测分数。使用ReLU激活函数和Dropout（p=0.1）防止过拟合。")
    p("formula", "h = ReLU(W_1 · x + b_1), &emsp; y_hat = W_2 · h + b_2")

    p("h2", "5.5&emsp;TempConv模型")
    p("body", "时间卷积网络（TMPc）使用多层1D卷积提取时间模式。每层包含Conv1d → BatchNorm → "
        "ReLU → Dropout。使用空洞卷积（dilation）扩大感受野，残差连接确保梯度稳定传播。")

    p("h2", "5.6&emsp;CrossSectionalRanker模型")
    p("body", "截面排序模型（CSR）在每个时间截面内对股票进行排序学习。使用Pairwise loss训练：")
    p("formula", "L = Sigma_{(i,j) in P} max(0, 1 − (s_i − s_j))")
    p("body", "其中P是正样本对集合，s_i和s_j分别是高收益和低收益股票的预测分数。")

    p("h2", "5.7&emsp;AdvancedRanker模型")
    p("body", "在CSR基础上加入多头自注意力机制，使用IC loss训练：")
    p("formula", "L = −IC(y_hat, y) + lambda · Var(y_hat)")
    p("body", "其中IC项优化排序质量，Var项防止分数塌缩。")

    p("h2", "5.8&emsp;TemporalFusionRanker模型")
    p("body", "多路融合模型（TFR）包含两条并行路径：时间路径（捕捉时间依赖）和截面路径"
        "（捕捉截面关系）。两条路径的输出通过门控融合机制结合。")

    p("h2", "5.9&emsp;训练策略")
    p("body", "所有模型使用统一的训练策略：")
    story.append(T(
        ["配置项", "值", "说明"],
        [
            ["优化器", "AdamW", "weight_decay=1e-4"],
            ["学习率调度", "Warmup + Cosine", "50步warmup + 余弦退火"],
            ["损失函数", "Huber / IC Loss", "GRU/MLP/TMPc用Huber，ADV/TFR用IC"],
            ["早停", "patience=8", "验证集IC连续8轮未提升则停止"],
            ["混合精度", "AMP", "加速训练，节省显存"],
            ["梯度裁剪", "max_norm=5.0", "防止梯度爆炸"],
        ],
        [30*mm, 40*mm, 85*mm],
    ))
    sp(4)

    p("h2", "5.10&emsp;交易策略")
    p("body", "采用行业分散 + 分数加权的调仓策略：")
    for i, t in enumerate([
        "持仓管理：目标持仓15只股票，每日调仓5只",
        "卖出规则：卖出持仓中预测分数最低的5只股票（全部清仓）",
        "买入规则：从非持仓中买入预测分数最高的10只股票（补到15只）",
        "行业约束：同一行业最多持有2只股票",
        "仓位分配：按预测分数加权",
    ], 1):
        p("bullet", f"({i}) {t}")
    p("body", "分数加权的权重计算如下：")
    p("formula", "s_i' = s_i − min(s) + 0.01, &emsp; w_i = s_i' / Sigma s_j'")
    p("body", "回测约束包括：手续费（买入0.025%，卖出0.025%+0.1%印花税）、滑点0.1%、T+1、最小100股、涨跌停限制。")

    # --- 第6章 ---
    p("h1", "6&emsp;评价指标")
    p("h2", "6.1&emsp;IC与ICIR")
    p("body", "<b>IC（Information Coefficient）</b>是预测分数与真实收益率的Spearman秩相关系数，"
        "衡量模型的排序能力。IC > 0.02通常被认为是有效的选股信号。")
    p("body", "<b>ICIR</b>是IC的均值除以IC的标准差，衡量IC的稳定性。ICIR > 0.5表示模型具有稳定的选股能力。")

    p("h2", "6.2&emsp;Sharpe Ratio")
    p("body", "夏普比率衡量风险调整后收益：")
    p("formula", "Sharpe = (R_p − R_f) / sigma_p")
    p("body", "其中R_p是组合收益率，R_f是无风险利率，sigma_p是组合波动率。Sharpe > 1表示策略具有良好的风险调整后收益。")

    p("h2", "6.3&emsp;最大回撤")
    p("body", "最大回撤是净值从峰值到谷值的最大跌幅，反映了策略在最坏情况下的损失程度。")

    # --- 第7章 ---
    p("h1", "7&emsp;结果与分析")
    p("h2", "7.1&emsp;总体结果")
    p("body", "表1给出了6种模型在2025年测试集上的评估结果。")
    p("caption", "表1：六模型2025测试集对比")
    story.append(T(
        ["模型", "IC", "ICIR", "Sharpe", "年化收益", "最大回撤", "终值"],
        [
            ["GRU", "0.0249", "0.307", "-6.020", "-92.2%", "-91.7%", "8.5万"],
            ["MLP", "0.0115", "0.199", "-0.138", "-55.7%", "-67.4%", "45.4万"],
            ["TMPc", "0.0106", "0.150", "0.736", "+18.1%", "-19.5%", "113.2万"],
            ["CSR", "0.0049", "0.059", "0.704", "+17.9%", "-24.9%", "112.4万"],
            ["ADV", "0.0204", "0.247", "-2.440", "-64.8%", "-64.1%", "35.2万"],
            ["TFR", "-0.0008", "-0.017", "0.055", "-1.8%", "-17.1%", "92.5万"],
        ],
        [20*mm, 20*mm, 20*mm, 20*mm, 20*mm, 20*mm, 20*mm],
    ))
    sp(4)
    p("body", "沪深300指数同期累计收益为+21.19%，作为基准参考。")

    p("h2", "7.2&emsp;关键发现分析")
    p("h3", "7.2.1&emsp;发现1：IC高不等于收益高")
    p("body", "GRU的IC最高（0.0249），ICIR也最高（0.307），但回测收益为-92.2%。"
        "原因是GRU的pred_std=0.088，预测分数分布非常集中，选股接近随机。")
    p("body", "相比之下，TMPc的IC较低（0.0106），但pred_std=0.026，分数分布更紧凑但排序更稳定。")

    p("h3", "7.2.2&emsp;发现2：简单模型可能更优")
    p("body", "TMPc和CSR是唯一正收益的模型，Sharpe分别为0.736和0.704。"
        "复杂模型（ADV、TFR）在有限数据上容易过拟合。")

    p("h3", "7.2.3&emsp;发现3：行业分散和分数加权有效")
    p("body", "行业分散约束使组合暴露更均衡；分数加权使高置信度股票获得更多资金。")

    # --- 第8章 ---
    p("h1", "8&emsp;比赛实践")
    p("h2", "8.1&emsp;比赛信息")
    story.append(T(
        ["项目", "内容"],
        [
            ["大赛名称", "深度学习基础-2026（同花顺模拟盘）"],
            ["比赛时间", "2026年6月1日 ~ 6月12日"],
            ["交易规则", "每日满仓，T+1交易"],
            ["初始资金", "100万元"],
        ],
        [35*mm, 120*mm],
    ))
    sp(4)

    p("h2", "8.2&emsp;部署策略")
    p("body", "比赛采用三模型集成策略：MLP + CSR + TMPc。集成方式为等权平均：")
    p("formula", "score_ensemble = (score_mlp + score_csr + score_tmpc) / 3")

    p("h2", "8.3&emsp;每日操作流程")
    for i, t in enumerate([
        "盘后：从云盘同步最新daily数据",
        "出分：运行预测脚本，三模型集成出分（约5分钟）",
        "调仓：生成调仓建议（含买卖股票、目标股数、权重分配）",
        "执行：次日9:30-15:00在同花顺模拟盘下单",
        "记录：执行完后更新持仓文件",
    ], 1):
        p("bullet", f"({i}) {t}")

    # --- 第9章 ---
    p("h1", "9&emsp;结论")
    p("h2", "9.1&emsp;主要贡献")
    for i, t in enumerate([
        "系统性对比了6种深度学习模型在A股截面选股任务上的性能",
        "设计了35维扩展特征，涵盖量价、基本面、资金流和截面排位等多个维度",
        "提出了行业分散+分数加权的调仓策略",
        "开发了完整的自动化工具链，支持每日的数据同步、预测、调仓和记录",
    ], 1):
        p("bullet", f"({i}) {t}")

    p("h2", "9.2&emsp;局限性与未来工作")
    p("body", "本项目存在以下局限性：训练数据有限；未考虑市场状态切换；特征工程依赖人工经验；"
        "集成策略使用简单等权平均。未来可引入更多数据源、探索强化学习仓位管理、研究市场状态检测。")

    # --- 附录 ---
    br()
    p("h1", "A&emsp;附录：超参数配置")
    story.append(T(
        ["模型", "学习率", "批大小", "隐藏维度", "窗口", "特殊设置"],
        [
            ["GRU", "3e-3", "2048", "128", "60", "no-amp"],
            ["MLP", "3e-3", "1024", "128", "60", "标准"],
            ["TMPc", "3e-3", "1024", "128", "60", "标准"],
            ["CSR", "3e-3", "1024", "128", "60", "标准"],
            ["ADV", "3e-3", "1024", "128", "60", "IC Loss"],
            ["TFR", "1.5e-3", "1024", "128", "60", "IC Loss"],
        ],
        [20*mm, 20*mm, 20*mm, 20*mm, 15*mm, 30*mm],
    ))

    # --- 参考文献 ---
    br()
    p("h1", "参考文献")
    refs = [
        "[1] Vaswani A, Shazeer N, et al. Attention Is All You Need[C]. NeurIPS, 2017.",
        "[2] Cho K, et al. Learning Phrase Representations using RNN Encoder-Decoder[C]. EMNLP, 2014.",
        "[3] Fischer T, Krauss C. Deep learning with LSTM for financial market predictions[J]. EJOR, 2018.",
        "[4] Fama E F, French K R. A five-factor asset pricing model[J]. JFE, 2015.",
        "[5] Bai S, et al. An Empirical Evaluation of Generic Convolutional and Recurrent Networks[J]. 2018.",
        "[6] Lim B, et al. Temporal Fusion Transformers[J]. International Journal of Forecasting, 2021.",
        "[7] Liu X, et al. DiT: Scalable Diffusion Models with Transformers[C]. ICCV, 2023.",
        "[8] Tushare金融数据接口[EB/OL]. https://tushare.pro",
    ]
    for r in refs:
        p("ref", r)

    doc.build(story)
    print(f"PDF 已生成: {path}")


if __name__ == "__main__":
    build_pdf("/raid/home/duws/ML-QEM/2026-DeepLearning-Project/report.pdf")
