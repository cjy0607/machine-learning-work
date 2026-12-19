"""Generate all figures for the reports from saved results."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.metrics import ece

plt.rcParams.update({
    "font.sans-serif": ["PingFang SC", "Heiti SC", "Arial Unicode MS"],
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 160,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C"]
FIGDIR = "figures"
os.makedirs(FIGDIR, exist_ok=True)
AMOUNT_BINS = [0, 1, 10, 50, 100, 500, 1000, np.inf]
AMOUNT_LABELS = ["0-1", "1-10", "10-50", "50-100", "100-500", "500-1k", ">1k"]


def load_data():
    df = pd.read_pickle("data/creditcard.pkl")
    df = df.drop_duplicates().reset_index(drop=True)
    df["log_amount"] = np.log1p(df["Amount"])
    df["hour"] = (df["Time"] // 3600) % 24
    return df


def fig_data_overview():
    df = load_data()
    n_neg, n_pos = int((df.Class == 0).sum()), int((df.Class == 1).sum())
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4))
    ax = axes[0, 0]
    ax.bar(["正常交易", "欺诈交易"], [n_neg, n_pos], color=[COLORS[0], COLORS[3]], width=0.55)
    ax.set_yscale("log")
    ax.set_ylabel("交易笔数（对数刻度）")
    ax.set_title("(a) 类别分布：0.167% 为正类")
    for i, v in enumerate([n_neg, n_pos]):
        ax.text(i, v * 1.25, f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(1, n_neg * 3)

    ax = axes[0, 1]
    df["tbin"] = (df["Time"] // (2 * 3600)).astype(int)
    g = df.groupby("tbin").agg(rows=("Class", "size"), frauds=("Class", "sum"))
    ax.bar(g.index, g.frauds, color=COLORS[1], alpha=0.85, label="欺诈笔数")
    ax.set_xlabel("相对时间（2 小时分箱）")
    ax.set_ylabel("欺诈笔数")
    ax2 = ax.twinx()
    ax2.plot(g.index, g.frauds / g.rows * 100, color=COLORS[3], marker="o", ms=2.5, lw=1.2, label="欺诈率")
    ax2.set_ylabel("欺诈率（%）", color=COLORS[3])
    ax2.tick_params(axis="y", colors=COLORS[3])
    ax.set_title("(b) 两日内的欺诈笔数与欺诈率")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False)

    ax = axes[1, 0]
    bins = np.linspace(0, 10, 60)
    ax.hist(df.loc[df.Class == 0, "log_amount"], bins=bins, density=True, histtype="step",
            color=COLORS[0], lw=1.6, label="正常")
    ax.hist(df.loc[df.Class == 1, "log_amount"], bins=bins, density=True, histtype="step",
            color=COLORS[3], lw=1.8, label="欺诈")
    ax.set_xlabel("log(1 + Amount)")
    ax.set_ylabel("密度")
    ax.set_title("(c) 交易金额分布（对数变换后）")
    ax.legend(frameon=False)

    ax = axes[1, 1]
    df["ab"] = pd.cut(df["Amount"], bins=AMOUNT_BINS, right=False, labels=AMOUNT_LABELS)
    h = df.groupby("ab", observed=True).agg(rows=("Class", "size"), frauds=("Class", "sum"))
    rate = h.frauds / h.rows * 100
    ax.bar(range(len(rate)), rate.values, color=COLORS[2], width=0.65)
    ax.set_xticks(range(len(rate)))
    ax.set_xticklabels(rate.index, rotation=25, ha="right")
    ax.set_xlabel("交易金额区间")
    ax.set_ylabel("欺诈率（%）")
    ax.set_title("(d) 不同金额区间的欺诈率")
    for i, (r, n) in enumerate(zip(rate.values, h.frauds.values)):
        ax.text(i, r + 0.03, f"{n}", ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, max(rate.max() * 1.25, 0.4))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig1_data_overview.png"))
    plt.close(fig)


def fig_pr_curves():
    df = pd.read_csv("results/model_predictions_test.csv")
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    order = ["HGB", "LR", "LR_weighted", "RF_balanced", "Focal", "IsolationForest"]
    for name in order:
        sub = df[df.model == name]
        if sub.empty:
            continue
        p, r, _ = precision_recall_curve(sub.y, sub.score)
        ap = average_precision_score(sub.y, sub.score)
        ax.plot(r, p, lw=1.7, label=f"{name} (AP={ap:.3f})", color=COLORS[order.index(name)])
    ax.axhline(df.y.mean(), color="gray", ls="--", lw=1, label=f"随机基线 ({df.y.mean():.4f})")
    ax.set_xlabel("召回率 Recall")
    ax.set_ylabel("精确率 Precision")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("测试集 Precision–Recall 曲线")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig2_pr_curves.png"))
    plt.close(fig)


def fig_calibration():
    """Tail calibration: mean predicted risk vs observed fraud rate at different review budgets."""
    tc = pd.read_csv("results/tail_calibration.csv")
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    styles = {"raw": ("原始输出", COLORS[0], "o"), "platt": ("Platt 校准", COLORS[1], "s"),
              "isotonic": ("Isotonic 校准", COLORS[2], "^")}
    for score, (label, color, marker) in styles.items():
        sub = tc[tc.score == score].sort_values("top_fraction")
        ax.plot(sub.mean_predicted_risk, sub.observed_fraud_rate, marker=marker, ms=5,
                lw=1.4, color=color, label=label)
    ax.plot([0.02, 1.2], [0.02, 1.2], "k--", lw=1, label="完全校准")
    # annotate the review budgets on the raw series
    sub = tc[tc.score == "raw"].sort_values("top_fraction")
    for _, r in sub.iterrows():
        lab = f"{r.top_fraction*100:g}%"
        ax.annotate(lab, xy=(r.mean_predicted_risk, r.observed_fraud_rate),
                    xytext=(-2, 8), textcoords="offset points", fontsize=7, color="#333333")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.02, 1.25); ax.set_ylim(0.02, 1.25)
    ax.set_xlabel("平均预测风险（对数刻度）")
    ax.set_ylabel("实际欺诈率（对数刻度）")
    ax.set_title("尾部校准：不同复核预算下的风险估计")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig3_calibration.png"))
    plt.close(fig)


def fig_cost_review():
    te = pd.read_csv("results/test_predictions.csv")
    thr = pd.read_csv("results/threshold_strategies.csv")
    y, p, amount = te.y.to_numpy(), te.p_cal.to_numpy(), te.Amount.to_numpy()
    n_pos = y.sum()
    total_amount = amount[y == 1].sum()
    thresholds = np.unique(np.r_[np.logspace(-4, 0, 220), [0.5]])
    costs = []
    for t in thresholds:
        pred = p >= t
        fp = np.sum((pred == 1) & (y == 0))
        fn = np.sum((pred == 0) & (y == 1))
        costs.append((fp + 100 * fn) / len(y) * 1000)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0))
    ax = axes[0]
    ax.semilogx(thresholds, costs, color=COLORS[0], lw=1.8)
    ax.set_xlabel("判决阈值（对数刻度）")
    ax.set_ylabel("代价 / 千笔交易")
    ax.set_title("(a) 阈值—代价曲线")
    marks = {
        "cost_optimal_calibrated": "验证集代价最优",
        "theory_threshold_1/101": "理论阈值 1/101",
        "fixed_0.5": "固定 0.5",
        "top_0.5pct_review": "复核率 0.5%",
        "top_1pct_review": "复核率 1%",
    }
    for k, label in marks.items():
        row = thr[thr.strategy == k]
        if len(row):
            t = float(row.iloc[0].threshold)
            c = (np.sum((p >= t) & (y == 0)) + 100 * np.sum((p < t) & (y == 1))) / len(y) * 1000
            ax.axvline(t, ls=":", color=COLORS[3], alpha=0.45, lw=0.8)
            ax.plot([t], [c], "o", color=COLORS[3], ms=4)
    ax.grid(alpha=0.25)

    ax = axes[1]
    order = np.argsort(-p)
    cum_amt = np.cumsum(amount[order] * (y[order] == 1)) / total_amount
    frac = np.arange(1, len(y) + 1) / len(y)
    ax.plot(frac * 100, cum_amt * 100, color=COLORS[2], lw=1.8)
    for j, r in enumerate([0.5, 1, 2, 5]):
        idx = int(len(y) * r / 100)
        ax.plot(r, cum_amt[idx] * 100, "o", color=COLORS[3], ms=4,
                label="红点：复核率 0.5%/1%/2%/5%" if j == 0 else None)
    ax.legend(loc="lower right", frameon=False)
    ax.set_xlabel("人工复核率（% ，按风险分数从高到低）")
    ax.set_ylabel("欺诈金额捕获率（%）")
    ax.set_title("(b) 复核预算—欺诈金额捕获")
    ax.set_xlim(0, 10); ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig4_cost_review.png"))
    plt.close(fig)


def fig_cv_comparison():
    cv = pd.read_csv("results/cv_results.csv")
    mapping = {
        "LR": "LR", "LR_weighted": "LR（加权）", "RF": "RF",
        "RF_balanced": "RF（平衡）", "HGB": "HGB", "HGB_weighted": "HGB（加权）",
        "IsolationForest": "Isolation Forest",
    }
    cv["name"] = cv.model.map(mapping)
    g = cv.groupby("name").agg(ap_mean=("ap", "mean"), ap_std=("ap", "std"),
                                auc_mean=("roc_auc", "mean"), auc_std=("roc_auc", "std"))
    g = g.sort_values("ap_mean")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0))
    ax = axes[0]
    ax.barh(g.index, g.ap_mean, xerr=g.ap_std, color=COLORS[0], alpha=0.85, error_kw={"ecolor": "#333", "lw": 0.8})
    ax.set_xlabel("AP（5 折均值 ± 标准差）")
    ax.set_title("(a) 平均精确率 AP")
    ax.grid(axis="x", alpha=0.25)
    ax = axes[1]
    ax.barh(g.index, g.auc_mean, xerr=g.auc_std, color=COLORS[2], alpha=0.85, error_kw={"ecolor": "#333", "lw": 0.8})
    ax.set_xlabel("ROC-AUC（5 折均值 ± 标准差）")
    ax.set_title("(b) ROC-AUC")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig5_cv_comparison.png"))
    plt.close(fig)


def fig_shap():
    sv = np.load("results/shap_values.npy")
    with open("results/shap_meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    names = meta["features"]
    imp = np.abs(sv).mean(axis=0)
    order = np.argsort(imp)[::-1][:15]
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    colors = []
    for i in order:
        n = names[i]
        colors.append(COLORS[1] if n == "log_amount" else (COLORS[2] if n.startswith("hour") else COLORS[0]))
    ax.barh([names[i] for i in order][::-1], imp[order][::-1], color=colors[::-1], alpha=0.9)
    ax.set_xlabel("平均绝对 SHAP 值")
    ax.set_title("测试集样本的全局特征重要性（TreeSHAP，n=2000）")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig6_shap_importance.png"))
    plt.close(fig)


def fig_error_analysis():
    te = pd.read_csv("results/test_predictions.csv")
    thr = pd.read_csv("results/threshold_strategies.csv")
    t = float(thr.loc[thr.strategy == "cost_optimal_calibrated", "threshold"].iloc[0])
    y, p, amount = te.y.to_numpy(), te.p_cal.to_numpy(), te.Amount.to_numpy()
    pred = (p >= t).astype(int)
    te["ab"] = pd.cut(te.Amount, bins=AMOUNT_BINS, right=False, labels=AMOUNT_LABELS)
    te["pred"] = pred
    te["tp"] = (te.y == 1) & (te.pred == 1)
    te["fn"] = (te.y == 1) & (te.pred == 0)
    te["fp"] = (te.y == 0) & (te.pred == 1)
    g = te.groupby("ab", observed=True).agg(fp=("fp", "sum"), fn=("fn", "sum"), tp=("tp", "sum"),
                                             frauds=("y", "sum"), rows=("y", "size"))
    g["recall"] = g.tp / g.frauds.replace(0, np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    ax = axes[0]
    x = np.arange(len(g))
    ax.bar(x - 0.2, g.fp, width=0.4, color=COLORS[0], label="误报 FP")
    ax.bar(x + 0.2, g.fn, width=0.4, color=COLORS[3], label="漏报 FN")
    ax.set_xticks(x); ax.set_xticklabels(g.index, rotation=25, ha="right")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("交易金额区间")
    ax.set_ylabel("笔数（对称对数刻度）")
    ax.set_title("(a) 误报与漏报的金额分布")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax = axes[1]
    ax.bar(x, g.recall.fillna(0) * 100, color=COLORS[2], alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(g.index, rotation=25, ha="right")
    ax.set_xlabel("交易金额区间")
    ax.set_ylabel("召回率（%）")
    ax.set_title("(b) 分金额区间的欺诈召回率")
    for i, (r, n) in enumerate(zip(g.recall.fillna(0) * 100, g.frauds)):
        ax.text(i, r + 3, f"{int(n)}笔", ha="center", fontsize=7)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig7_error_analysis.png"))
    plt.close(fig)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10.0, 4.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    stages = [
        ("数据层", ["OpenML 信用卡数据", "去重 / 缺失审查", "log 金额与时间相位", "随机与时间划分"],
         "#DCE9F7"),
        ("方法层", ["类别权重 / 重采样", "LR / RF / HGB / IF", "Focal Loss 逻辑回归", "Platt / Isotonic 校准"],
         "#FBE3D6"),
        ("分析层", ["PR-AUC / ROC-AUC", "代价曲线与阈值", "时间漂移验证", "SHAP / 错误分析"],
         "#DDEEDC"),
        ("决策层", ["自动通过 / 人工复核", "复核预算与捕获率", "阈值迁移监控", "再校准与再训练"],
         "#E8E0F0"),
    ]
    xs = [0.015, 0.265, 0.515, 0.765]
    for (title, bullets, color), x in zip(stages, xs):
        box = FancyBboxPatch((x, 0.12), 0.22, 0.74, boxstyle="round,pad=0.01,rounding_size=0.02",
                             linewidth=1.0, edgecolor="#555555", facecolor=color)
        ax.add_patch(box)
        ax.text(x + 0.11, 0.80, title, ha="center", va="center", fontsize=16, weight="bold")
        for j, b in enumerate(bullets):
            ax.text(x + 0.015, 0.66 - j * 0.14, "• " + b, ha="left", va="center", fontsize=12.0)
    for x in xs[:-1]:
        arr = FancyArrowPatch((x + 0.225, 0.49), (x + 0.26, 0.49),
                              arrowstyle="-|>", mutation_scale=14, linewidth=1.2, color="#555555")
        ax.add_patch(arr)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig8_pipeline.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_data_overview(); print("fig1", flush=True)
    fig_pr_curves(); print("fig2", flush=True)
    fig_calibration(); print("fig3", flush=True)
    fig_cost_review(); print("fig4", flush=True)
    fig_cv_comparison(); print("fig5", flush=True)
    fig_shap(); print("fig6", flush=True)
    fig_error_analysis(); print("fig7", flush=True)
    fig_pipeline(); print("fig8", flush=True)
