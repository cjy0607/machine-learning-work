# 面向极端类别不平衡的信用卡欺诈检测

机器学习课程项目：**代价敏感学习、概率校准与阈值迁移**

本项目以公开的 ULB 信用卡欺诈数据集为对象，完成“数据清洗—特征工程—不平衡处理—概率校准—代价阈值—时间外推—错误分析”的完整闭环。代码、结果与图表均可复现；报告中的主要实验数字都能在 `results/` 中找到对应记录。

## 主要结果

| 项目 | 结果 |
|---|---|
| 去重后交易数 / 欺诈数 | 283,726 / 473（0.167%） |
| 主模型 | HistGradientBoosting（验证集选择 w=1） |
| 5 折 CV AP | HGB w=1：0.831 ± 0.018；HGB w=20：0.847 ± 0.017 |
| 独立测试集 AP / ROC-AUC | 0.861 / 0.977 |
| 固定 0.5 阈值 | 精确率 0.962，召回率 0.789，代价 35.3/千笔 |
| 验证集代价最优（原始分数） | 精确率 0.371，召回率 0.905，代价 18.4/千笔，复核率 0.41% |
| Platt 校准代价最优 | 精确率 0.399，召回率 0.895，代价 19.9/千笔，复核率 0.375% |
| 理论阈值 1/101 | 召回率 0.884，代价 21.5/千笔 |
| 测试集 oracle | 18.3/千笔 |
| 尾部校准（复核率 0.5%） | 原始分数预测风险 26.0% vs 实际 28.4% |
| 时间外推 AP（HGB 原始） | 0.768（低于随机划分） |

![PR curves](figures/fig2_pr_curves.png)

## 目录

```text
.
├── src/
│   ├── data.py                 # 读取 ARFF、去重、特征工程、时间切分
│   ├── metrics.py              # AP/AUC/Brier/ECE/代价等指标
│   ├── focal.py                # Focal Loss 逻辑回归（numpy + scipy）
│   ├── download_data.py        # 从 OpenML 下载数据
│   └── prepare_data.py         # 生成 data/creditcard.pkl（作图脚本使用）
├── run_experiments.py          # 主实验：数据层/损失层/校准/阈值/CV/时间外推/消融/SHAP/bootstrap
├── supplement_cv.py            # 数据层方法与 HGB w=20 的补充 5 折 CV
├── supplement_focal_cv.py      # Focal Loss 的 5 折 CV
├── postprocess_cv.py           # 统一 HGB 加权 CV 口径
├── postprocess_threshold.py    # Platt 校准、阈值重算与尾部校准
├── make_model_predictions.py   # 生成各模型测试集分数（PR 曲线）
├── make_figures.py             # 生成全部图表
├── results/                    # 指标 CSV/JSON、预测分数、SHAP 值
├── figures/                    # 报告图表
├── data/                       # 数据下载说明（原始数据不纳入版本控制）
├── requirements.txt
└── .gitignore
```

## 数据

数据为 OpenML `creditcard` v1（ULB Credit Card Fraud Detection）：

- 下载地址：<https://api.openml.org/data/v1/download/1673544/creditcard.arff>
- 文件大小：150,829,308 bytes；MD5：`178bcf9bb1f31a3dfe12d0e577884add`
- 原始 284,807 笔、492 笔欺诈；去掉 1,081 条完全重复记录（含 19 条欺诈）后为 283,726 笔、473 笔欺诈。
- `V1`–`V28` 是 PCA 匿名分量；`Time` 是相对第一笔交易的秒数；`Amount` 是交易金额。

原始数据不提交到 Git。运行 `python src/download_data.py` 下载，`python src/prepare_data.py` 生成作图用的 pickle。

## 方法概述

- **数据层**：类别权重（w=5/20/balanced）、随机欠采样（1:10）、SMOTE（正类 5%）、随机过采样（正类 5%）。所有重采样只在训练集/训练折内进行。
- **模型**：逻辑回归、随机森林、HistGradientBoosting、Isolation Forest（无监督基线）、Focal Loss 逻辑回归。
- **损失层**：Focal Loss，验证集搜索 α∈{0.25,0.5,0.75,0.9}、γ∈{1,2,3}。
- **校准**：原始输出、Platt 缩放、Isotonic 回归；用 2 折交叉拟合在验证集上选择阈值，测试集用完整验证集拟合的校准器。
- **决策**：固定 0.5、验证集 F1 最优、验证集代价最优、理论阈值 1/101、复核预算 0.5%/1%；代价 C_FP=1、C_FN=100。
- **验证**：随机分层 60/20/20、5 折分层 CV、时间外推（<24h / 24–32h / ≥32h）。

## 复现

推荐 Python 3.9；依赖见 `requirements.txt`。

```bash
python src/download_data.py
python src/prepare_data.py
python run_experiments.py
python supplement_cv.py
python supplement_focal_cv.py
python postprocess_cv.py
python postprocess_threshold.py
python make_model_predictions.py
python make_figures.py
```

主实验约 15–20 分钟（主要耗时在随机森林的 5 折 CV）。所有随机种子固定为 42。主要产物：

- `results/summary.json`：数据统计、划分、权重选择、最终指标、bootstrap 区间、阈值迁移；
- `results/cv_results.csv`：7 个模型的 5 折 CV；
- `results/data_level_lr.csv` / `data_level_lr_cv.csv`：数据层方法；
- `results/focal_grid.csv` / `focal_test.csv` / `focal_cv.csv`：Focal Loss；
- `results/calibration.csv`、`threshold_strategies.csv`、`tail_calibration.csv`；
- `results/temporal.csv`、`feature_ablation.csv`、`duplicate_ablation.json`；
- `results/test_predictions.csv`、`val_predictions.csv`、`shap_values.npy`；
- `figures/*.png`。

## 复现注意事项

1. **先划分，再重采样**。若在划分前做 SMOTE，测试集将包含合成样本，指标不可比。
2. `Time` 只能用于时间切分，不能作为特征；相对时段特征的含义受数据起点未知的限制。
3. 本数据只有两天、一个数据集，结论不应直接外推到其他银行或更长周期。
4. 成本参数 C_FP=1、C_FN=100 是示例性的；真实业务应根据单笔欺诈金额、复核成本等重新估计。
5. `V1`–`V28` 是匿名 PCA 特征，SHAP 结果只能说明模型依赖哪些分量，不能直接对应业务语义。

## 环境

```text
numpy 2.0.2
pandas 2.3.3
scipy 1.13.1
scikit-learn 1.6.1
imbalanced-learn 0.12.4
matplotlib 3.9.4
shap 0.49.1
```

## 引用

如果使用本仓库，请引用数据集论文：

> A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE SSCI, 2015. DOI: 10.1109/SSCI.2015.33.
