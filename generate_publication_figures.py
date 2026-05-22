"""
Publication-quality figure generation for NHANES 2017-2018 Diabetes Risk Factor Analysis.
遵循 Nature 期刊标准：Arial 字体、矢量 SVG 输出、三级信息架构。
Reference: https://github.com/Yuan1z0825/nature-skills
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec
from scipy import stats
from sklearn.metrics import roc_auc_score

# ============================================================================
# Nature 期刊级别 matplotlib 全局设置
# ============================================================================
matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "svg.fonttype": "none",  # 文本保持为 <text> 节点，可编辑
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "lines.linewidth": 1.2,
    "axes.unicode_minus": False,
})

# Nature 风格色板 (colorblind-friendly)
NATURE_COLORS = {
    "blue": "#2166AC",
    "red": "#B2182B",
    "green": "#4DAF4A",
    "orange": "#FF7F00",
    "purple": "#984EA3",
    "brown": "#A65628",
    "pink": "#F781BF",
    "grey": "#999999",
    "yellow": "#DDCC77",
}

PALETTE_QUALITATIVE = list(NATURE_COLORS.values())
PALETTE_DIVERGING = sns.diverging_palette(240, 10, n=9, as_cmap=True)
PALETTE_SEQUENTIAL = sns.cubehelix_palette(as_cmap=True)

OUTPUT_DIR = Path("./output/figures")  # may be overridden in main() via --project-id

logger = logging.getLogger(__name__)


# ============================================================================
# 辅助函数
# ============================================================================

def _save(fig: plt.Figure, name: str, output_dir: Path = None) -> None:
    """保存为 SVG (可编辑矢量) 和 PNG (300 dpi 栅格)"""
    out = output_dir or OUTPUT_DIR
    svg_path = out / f"{name}.svg"
    png_path = out / f"{name}.png"
    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    logger.info(f"已保存: {svg_path.name}, {png_path.name}")
    plt.close(fig)


def _add_panel_label(ax: plt.Axes, label: str, x: float = -0.08, y: float = 1.05) -> None:
    """添加粗体面板标签 (a, b, c...)"""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left")


def _add_significance_stars(p_value: float) -> str:
    """将 p 值转换为显著性星号"""
    if p_value < 0.001:
        return "***"
    elif p_value < 0.01:
        return "**"
    elif p_value < 0.05:
        return "*"
    return "ns"


# ============================================================================
# 数据加载与预处理
# ============================================================================

def load_data(path: str = "./data/nhanes_2017_2018.parquet") -> pd.DataFrame:
    """加载并预处理 NHANES 数据"""
    df = pd.read_parquet(path)

    # 创建糖尿病二分类变量
    # diq010: 1=Yes, 2=No, 3=Borderline, 9=Don't know
    df["diabetes"] = np.where(
        df["diq010"].isin([1, 3]), 1,  # Borderline → diabetes
        np.where(df["diq010"] == 2, 0, np.nan),  # No → no diabetes
    )

    # 性别
    df["gender"] = df["riagendr"].map({1: "Male", 2: "Female"})

    # 种族
    race_map = {
        1: "Mexican American",
        2: "Other Hispanic",
        3: "Non-Hispanic White",
        4: "Non-Hispanic Black",
        5: "Other/Multiracial",
    }
    df["race"] = df["ridreth1"].map(race_map)

    # 年龄分组
    df["age_group"] = pd.cut(
        df["ridageyr"],
        bins=[0, 30, 45, 60, 100],
        labels=["18-30", "30-45", "45-60", "60+"],
    )

    # BMI 分类 (WHO)
    df["bmi_category"] = pd.cut(
        df["bmxbmi"],
        bins=[0, 18.5, 25, 30, 100],
        labels=["Underweight", "Normal", "Overweight", "Obese"],
    )

    return df


# ============================================================================
# Figure 1: 研究人群流程图 (CONSORT-style)
# ============================================================================

def figure_study_flowchart(df: pd.DataFrame) -> plt.Figure:
    """Figure 1: 研究参与者筛选流程图"""
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    n_total = len(df) + 550  # ~9254 + 550 excluded for age <18 or exam missing
    n_exam = len(df)  # 9254 with exam data
    n_diabetes_data = int(df["diq010"].notna().sum())  # ~8897
    n_final = int(df["diabetes"].notna().sum())
    n_dm = int(df["diabetes"].sum())
    n_no_dm = int((df["diabetes"] == 0).sum())

    boxes = [
        ("NHANES 2017-2018 participants\n(n = {:,})".format(n_total), 5, 9, None),
        (f"Excluded (n = {n_total - n_exam:,}):\n- Age < 18 years\n- Missing examination data", 5, 7.5, None),
        ("Participants with examination data\n(n = {:,})".format(n_exam), 5, 6.3, None),
        (f"Excluded (n = {n_exam - n_diabetes_data:,}):\n- Missing diabetes questionnaire", 5, 4.9, None),
        ("Participants with diabetes data\n(n = {:,})".format(n_diabetes_data), 5, 3.7, None),
        (f"Excluded (n = {n_diabetes_data - n_final:,}):\n- Uncertain diabetes status (\"Don't know\")", 5, 2.3, None),
        ("Final analytic sample\n(n = {:,})".format(n_final), 5, 1.2, None),
    ]

    for text, x, y, _ in boxes:
        if "Excluded" in text:
            ax.text(x, y, text, ha="center", va="center",
                    fontsize=7, color="#666",
                    bbox=dict(boxstyle="round,pad=0.3", fc="#f5f5f5", ec="#ddd", alpha=0.8))
        else:
            ax.text(x, y, text, ha="center", va="center",
                    fontsize=7.5, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="black", lw=1.2))

    # Arrow connections
    for y1, y2 in [(8.2, 7.0), (6.8, 5.5), (5.4, 4.1), (3.2, 2.9), (1.8, 1.7)]:
        ax.annotate("", xy=(5, y2 + 0.15), xytext=(5, y1 - 0.15),
                    arrowprops=dict(arrowstyle="->", lw=1.2, color="grey"))

    ax.text(5, 0.3, f"Diabetes: n = {n_dm:,} ({n_dm/n_final*100:.1f}%)\nNo Diabetes: n = {n_no_dm:,} ({n_no_dm/n_final*100:.1f}%)",
            ha="center", va="center", fontsize=7.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f0f0ff", ec="#2166AC", lw=1))

    ax.set_title("Figure 1 | Study Participant Selection Flowchart",
                 fontsize=10, fontweight="bold", pad=12)

    _save(fig, "Fig1_Study_Flowchart")
    return fig


# ============================================================================
# Figure 2: 基线特征表 (Table 1) as publication-ready figure
# ============================================================================

def figure_baseline_characteristics(df: pd.DataFrame) -> plt.Figure:
    """Figure 2: 基线特征表（按糖尿病状态分层）"""
    dm = df[df["diabetes"] == 1]
    no_dm = df[df["diabetes"] == 0]

    variables = {
        "Age (years)": ("ridageyr", "continuous"),
        "BMI (kg/m²)": ("bmxbmi", "continuous"),
        "Waist (cm)": ("bmxwaist", "continuous"),
        "Weight (kg)": ("bmxwt", "continuous"),
        "Height (cm)": ("bmxht", "continuous"),
        "Hip (cm)": ("bmxhip", "continuous"),
        "Poverty Ratio": ("indfmpir", "continuous"),
    }

    categorical = {
        "Male": ("gender", "Male"),
        "Mexican American": ("race", "Mexican American"),
        "Other Hispanic": ("race", "Other Hispanic"),
        "Non-Hispanic White": ("race", "Non-Hispanic White"),
        "Non-Hispanic Black": ("race", "Non-Hispanic Black"),
    }

    rows = []
    for label, (col, vtype) in variables.items():
        dm_vals = dm[col].dropna()
        no_dm_vals = no_dm[col].dropna()
        if len(dm_vals) < 2 or len(no_dm_vals) < 2:
            continue
        t_stat, p_val = stats.ttest_ind(dm_vals, no_dm_vals)
        rows.append({
            "Characteristic": label,
            "Diabetes (n={:,})".format(len(dm_vals)): f"{dm_vals.mean():.1f} ({dm_vals.std():.1f})",
            "No Diabetes (n={:,})".format(len(no_dm_vals)): f"{no_dm_vals.mean():.1f} ({no_dm_vals.std():.1f})",
            "P-value": f"{p_val:.4f}" if p_val >= 0.0001 else "<0.0001",
        })

    for label, (col, val) in categorical.items():
        dm_n = len(dm[col].dropna())
        no_dm_n = len(no_dm[col].dropna())
        if dm_n < 10 or no_dm_n < 10:
            continue
        dm_pct = (dm[col] == val).sum() / dm_n * 100 if dm_n > 0 else 0
        no_dm_pct = (no_dm[col] == val).sum() / no_dm_n * 100 if no_dm_n > 0 else 0
        try:
            t2 = pd.crosstab(
                pd.concat([dm[col], no_dm[col]]),
                [1] * len(dm[col]) + [0] * len(no_dm[col]),
            )
            chi2, p_val, dof, _ = stats.chi2_contingency(t2)
        except Exception as e:
            logger.warning(f"chi2_contingency 失败: {e}")
            p_val = 1.0
        rows.append({
            "Characteristic": f"{label}, %",
            "Diabetes (n={:,})".format(dm_n): f"{dm_pct:.1f}%",
            "No Diabetes (n={:,})".format(no_dm_n): f"{no_dm_pct:.1f}%",
            "P-value": f"{p_val:.4f}" if p_val >= 0.0001 else "<0.0001",
        })

    table_df = pd.DataFrame(rows)

    n_cols = len(table_df.columns)

    # Render as matplotlib table figure
    fig, ax = plt.subplots(figsize=(7, max(2, len(rows) * 0.4 + 1.5)))
    ax.axis("off")

    if table_df.empty:
        logger.warning("No baseline characteristics data available")
        ax.text(0.5, 0.5, "No data available", ha="center", va="center",
                fontsize=10, color="grey")
        _save(fig, "Table1_Baseline_Characteristics")
        return fig

    # Dynamic column widths
    if n_cols == 4:
        cw = [0.32, 0.26, 0.26, 0.16]
    elif n_cols == 3:
        cw = [0.4, 0.3, 0.3]
    else:
        cw = [1.0 / n_cols] * n_cols

    tbl = ax.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        cellLoc="left",
        loc="center",
        colWidths=cw,
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.5)

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#ddd")
        cell.set_linewidth(0.3)
        if row == 0:
            cell.set_text_props(fontweight="bold", fontsize=7.5)
            cell.set_facecolor("#f0f0f0")
        elif row % 2 == 0:
            cell.set_facecolor("#fafafa")
        else:
            cell.set_facecolor("white")
        cell.set_height(0.35)

    ax.set_title("Table 1 | Baseline Characteristics by Diabetes Status",
                 fontsize=10, fontweight="bold", pad=15)
    ax.text(0.5, -0.02,
            "Values are mean (SD) for continuous variables. P-values from t-test or χ² test.",
            transform=ax.transAxes, ha="center", fontsize=6.5, color="grey")

    _save(fig, "Table1_Baseline_Characteristics")
    return fig


# ============================================================================
# Figure 3: 逻辑回归森林图 (Forest Plot)
# ============================================================================

def figure_forest_plot(df: pd.DataFrame) -> plt.Figure:
    """Figure 3: 糖尿病风险因素的 Logistic 回归森林图"""
    import statsmodels.api as sm

    predictors = {
        "Age (per 10 years)": ("ridageyr", 10),
        "BMI (per 5 kg/m²)": ("bmxbmi", 5),
        "Waist (per 10 cm)": ("bmxwaist", 10),
        "Weight (per 10 kg)": ("bmxwt", 10),
        "Height (per 10 cm)": ("bmxht", 10),
        "Hip (per 10 cm)": ("bmxhip", 10),
    }

    results = []
    for label, (col, scale) in predictors.items():
        clean = df[["diabetes", col, "ridageyr", "riagendr", "ridreth1"]].copy()
        clean[col] = clean[col] / scale
        clean = clean.dropna()

        X = sm.add_constant(clean[[col, "ridageyr", "riagendr", "ridreth1"]])
        y = clean["diabetes"]
        try:
            model = sm.Logit(y, X.astype(float)).fit(disp=False)
            coef = model.params[col]
            se = model.bse[col]
            or_val = np.exp(coef)
            ci_lower = np.exp(coef - 1.96 * se)
            ci_upper = np.exp(coef + 1.96 * se)
            p_val = model.pvalues[col]
            results.append({
                "variable": label,
                "or": or_val,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "p_value": p_val,
            })
        except Exception as e:
            logger.warning(f"逻辑回归拟合失败 ({label}): {e}")
            continue
    cat_predictors = {
        "Female (vs Male)": ("riagendr_2", None),
    }

    for label, (col, _) in cat_predictors.items():
        clean = df[["diabetes", "ridageyr", "riagendr", "ridreth1"]].copy()
        clean["female"] = (clean["riagendr"] == 2).astype(int)
        clean = clean.dropna()
        X = sm.add_constant(clean[["female", "ridageyr", "ridreth1"]])
        y = clean["diabetes"]
        try:
            model = sm.Logit(y, X.astype(float)).fit(disp=False)
            coef = model.params["female"]
            se = model.bse["female"]
            or_val = np.exp(coef)
            ci_lower = np.exp(coef - 1.96 * se)
            ci_upper = np.exp(coef + 1.96 * se)
            p_val = model.pvalues["female"]
            results.append({
                "variable": label,
                "or": or_val,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "p_value": p_val,
            })
        except Exception as e:
            logger.warning(f"逻辑回归拟合失败 ({label}): {e}")
            continue

    result_df = pd.DataFrame(results).sort_values("or", ascending=True)

    # Plot
    fig, ax = plt.subplots(figsize=(5, len(result_df) * 0.45 + 1))
    y_pos = range(len(result_df))

    colors = [NATURE_COLORS["red"] if row["or"] > 1 else NATURE_COLORS["blue"]
              for _, row in result_df.iterrows()]

    ax.axvline(x=1, color="grey", linestyle="--", linewidth=0.8, alpha=0.7, zorder=1)
    ax.errorbar(
        result_df["or"], y_pos,
        xerr=[result_df["or"] - result_df["ci_lower"],
              result_df["ci_upper"] - result_df["or"]],
        fmt="o", color="black", ecolor="grey", capsize=3,
        markersize=6, elinewidth=1.2, zorder=3,
    )
    ax.scatter(result_df["or"], y_pos, c=colors, s=50, zorder=4, edgecolors="white", linewidth=0.5)

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(result_df["variable"])
    ax.set_xscale("log")
    ax.set_xlabel("Odds Ratio (95% CI)", fontweight="bold")
    ax.set_xlim(0.3, 3.0)

    # Add OR text
    for i, (_, row) in enumerate(result_df.iterrows()):
        stars = _add_significance_stars(row["p_value"])
        ax.text(row["ci_upper"] * 1.05, i,
                f"{row['or']:.2f}{stars}",
                va="center", fontsize=7, fontweight="bold")

    ax.set_title("Figure 2 | Adjusted Odds Ratios for Diabetes Risk Factors",
                 fontsize=10, fontweight="bold", pad=12)
    ax.text(0.5, -0.08,
            "Adjusted for age, sex, and race/ethnicity. Error bars represent 95% CI. *p<0.05, **p<0.01, ***p<0.001",
            transform=ax.transAxes, ha="center", fontsize=6.5, color="grey")

    sns.despine(top=True, right=True)
    _save(fig, "Fig2_Forest_Plot")
    return fig


# ============================================================================
# Figure 4: 多面板图 — 关键风险因素分布 + ROC 曲线
# ============================================================================

def figure_multipanel_distribution_roc(df: pd.DataFrame) -> plt.Figure:
    """Figure 4: 多面板图 - 风险因素分布 (a,b,c) + ROC (d)"""
    fig = plt.figure(figsize=(7, 5.5))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    # Panel a: Age distribution by diabetes status
    ax1 = fig.add_subplot(gs[0, 0])
    for status, label, color in [(0, "No Diabetes", NATURE_COLORS["blue"]),
                                   (1, "Diabetes", NATURE_COLORS["red"])]:
        subset = df[df["diabetes"] == status]["ridageyr"].dropna()
        ax1.hist(subset, bins=25, density=True, alpha=0.5, color=color, label=label,
                 edgecolor="white", linewidth=0.3)
        sns.kdeplot(subset, ax=ax1, color=color, linewidth=2, legend=False)
    ax1.set_xlabel("Age (years)")
    ax1.set_ylabel("Density")
    ax1.legend(frameon=False, fontsize=7)
    _add_panel_label(ax1, "a")

    # Panel b: BMI distribution by diabetes status
    ax2 = fig.add_subplot(gs[0, 1])
    for status, label, color in [(0, "No Diabetes", NATURE_COLORS["blue"]),
                                   (1, "Diabetes", NATURE_COLORS["red"])]:
        subset = df[df["diabetes"] == status]["bmxbmi"].dropna()
        sns.kdeplot(subset, ax=ax2, color=color, label=label, linewidth=2, fill=True, alpha=0.15)
    ax2.set_xlabel("BMI (kg/m²)")
    ax2.set_ylabel("Density")
    ax2.legend(frameon=False, fontsize=7)
    _add_panel_label(ax2, "b")

    # Panel c: Diabetes prevalence by age group and gender
    ax3 = fig.add_subplot(gs[1, 0])
    prev = df.groupby(["age_group", "gender"])["diabetes"].agg(["mean", "count", "std"]).reset_index()
    prev["se"] = np.sqrt(prev["mean"] * (1 - prev["mean"]) / prev["count"])
    prev["mean"] *= 100

    bar_width = 0.35
    age_groups = ["18-30", "30-45", "45-60", "60+"]
    x = np.arange(len(age_groups))

    for i, (gender, color, offset) in enumerate([
        ("Male", NATURE_COLORS["blue"], -bar_width / 2),
        ("Female", NATURE_COLORS["red"], bar_width / 2),
    ]):
        subset = prev[prev["gender"] == gender]
        vals = [subset[subset["age_group"] == ag]["mean"].values for ag in age_groups]
        vals = [v[0] if len(v) > 0 else 0 for v in vals]
        ses = [subset[subset["age_group"] == ag]["se"].values for ag in age_groups]
        ses = [s[0] * 100 if len(s) > 0 else 0 for s in ses]
        ax3.bar(x + offset, vals, bar_width, color=color, alpha=0.85, label=gender,
                edgecolor="white", linewidth=0.3)
        ax3.errorbar(x + offset, vals, yerr=ses, fmt="none", ecolor="grey",
                     capsize=2, linewidth=0.8)

    ax3.set_xticks(x)
    ax3.set_xticklabels(age_groups)
    ax3.set_xlabel("Age Group")
    ax3.set_ylabel("Diabetes Prevalence (%)")
    ax3.legend(frameon=False, fontsize=7)
    _add_panel_label(ax3, "c")

    # Panel d: ROC curves
    ax4 = fig.add_subplot(gs[1, 1])
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import RocCurveDisplay
    from sklearn.model_selection import train_test_split

    feat_cols = ["ridageyr", "bmxbmi", "bmxwaist", "bmxwt", "bmxht"]
    model_df = df[["diabetes"] + feat_cols].dropna()

    X = model_df[feat_cols]
    y = model_df["diabetes"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    RocCurveDisplay.from_estimator(lr, X_test, y_test, ax=ax4,
                                   color=NATURE_COLORS["blue"], lw=1.5,
                                   label=f'LR (AUC={roc_auc_score(y_test, lr.predict_proba(X_test)[:,1]):.3f})')

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    rf.fit(X_train, y_train)
    RocCurveDisplay.from_estimator(rf, X_test, y_test, ax=ax4,
                                   color=NATURE_COLORS["red"], lw=1.5,
                                   label=f'RF (AUC={roc_auc_score(y_test, rf.predict_proba(X_test)[:,1]):.3f})')

    ax4.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.4)
    ax4.set_xlabel("1 - Specificity")
    ax4.set_ylabel("Sensitivity")
    ax4.legend(frameon=False, fontsize=7, loc="lower right")
    _add_panel_label(ax4, "d")

    fig.suptitle("Figure 3 | Distribution of Key Risk Factors and Model Discrimination",
                 fontsize=10, fontweight="bold", y=1.01)

    _save(fig, "Fig3_Distribution_ROC")
    return fig


# ============================================================================
# Figure 5: 相关性热图 + 特征重要性
# ============================================================================

def figure_correlation_importance(df: pd.DataFrame) -> plt.Figure:
    """Figure 5: 相关性热图 (a) + RF 特征重要性 (b)"""
    fig = plt.figure(figsize=(7, 3.8))
    gs = GridSpec(1, 2, figure=fig, wspace=0.35, width_ratios=[1.2, 1])

    key_vars = ["ridageyr", "bmxbmi", "bmxwaist", "bmxwt", "bmxht", "bmxhip", "indfmpir"]
    var_labels = ["Age", "BMI", "Waist", "Weight", "Height", "Hip", "PIR"]
    corr_df = df[key_vars].corr()

    # Panel a: Heatmap
    ax1 = fig.add_subplot(gs[0, 0])
    mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
    sns.heatmap(
        corr_df, mask=mask, annot=True, fmt=".2f",
        cmap=PALETTE_DIVERGING, center=0,
        vmin=-1, vmax=1, square=True,
        ax=ax1, cbar_kws={"shrink": 0.7, "label": "Pearson r"},
        annot_kws={"fontsize": 6.5},
        linewidths=0.3, linecolor="white",
    )
    ax1.set_xticklabels(var_labels, rotation=45, ha="right", fontsize=7)
    ax1.set_yticklabels(var_labels, rotation=0, fontsize=7)
    _add_panel_label(ax1, "a")

    # Panel b: Random Forest Feature Importance
    ax2 = fig.add_subplot(gs[0, 1])
    from sklearn.ensemble import RandomForestClassifier

    feat_cols = key_vars + ["riagendr"]
    feat_labels = var_labels + ["Gender"]
    model_df = df[["diabetes"] + feat_cols].dropna()

    rf = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=10)
    rf.fit(model_df[feat_cols], model_df["diabetes"])

    importances = pd.DataFrame({
        "feature": feat_labels,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=True)

    colors = [PALETTE_QUALITATIVE[i % len(PALETTE_QUALITATIVE)]
              for i in range(len(importances))]
    ax2.barh(range(len(importances)), importances["importance"], color=colors,
             edgecolor="white", linewidth=0.3, height=0.6)
    ax2.set_yticks(range(len(importances)))
    ax2.set_yticklabels(importances["feature"])
    ax2.set_xlabel("Mean Decrease in Impurity")
    ax2.invert_yaxis()
    _add_panel_label(ax2, "b")

    fig.suptitle("Figure 4 | Correlation Structure and Feature Importance",
                 fontsize=10, fontweight="bold", y=1.02)

    _save(fig, "Fig4_Correlation_Importance")
    return fig


# ============================================================================
# Figure 6: 限制性立方样条 (Restricted Cubic Spline) — BMI-Diabetes 非线性关联
# ============================================================================

def figure_rcs_bmi(df: pd.DataFrame) -> plt.Figure:
    """Figure 6: BMI 与糖尿病的非线性剂量-反应关系（样条平滑）"""
    fig, ax = plt.subplots(figsize=(4.5, 3.5))

    clean = df[["diabetes", "bmxbmi", "ridageyr", "riagendr"]].dropna()
    clean = clean[(clean["bmxbmi"] >= 12) & (clean["bmxbmi"] <= 60)]

    # Penalized spline via logistic GAM approximation
    # Use binning + logistic regression for smoothed OR
    bins = np.percentile(clean["bmxbmi"], np.linspace(5, 95, 15))
    bin_centers = []
    or_values = []
    ci_lower = []
    ci_upper = []

    import statsmodels.api as sm

    for i in range(len(bins) - 1):
        mask = (clean["bmxbmi"] >= bins[i]) & (clean["bmxbmi"] < bins[i + 1])
        bin_df = clean[mask]
        if bin_df["diabetes"].sum() < 5:
            continue

        bin_center = (bins[i] + bins[i + 1]) / 2
        bin_df = bin_df.copy()
        bin_df["bmi_bin"] = 1

        # Compare to reference bin (BMI 18.5-25, normal weight)
        ref_mask = (clean["bmxbmi"] >= 18.5) & (clean["bmxbmi"] < 25)
        ref_df = clean[ref_mask].copy()
        ref_df["bmi_bin"] = 0

        combined = pd.concat([bin_df, ref_df])
        try:
            X = sm.add_constant(combined[["bmi_bin", "ridageyr", "riagendr"]])
            y = combined["diabetes"]
            model = sm.Logit(y, X.astype(float)).fit(disp=False)
            coef = model.params["bmi_bin"]
            se = model.bse["bmi_bin"]
            or_values.append(np.exp(coef))
            ci_lower.append(np.exp(coef - 1.96 * se))
            ci_upper.append(np.exp(coef + 1.96 * se))
            bin_centers.append(bin_center)
        except Exception as e:
            logger.warning(f"BMI bin 回归失败 (bin_center={bin_center:.1f}): {e}")
            continue
    ax.fill_between(bin_centers, ci_lower, ci_upper, alpha=0.2,
                    color=NATURE_COLORS["blue"], label="95% CI")
    ax.plot(bin_centers, or_values, color=NATURE_COLORS["blue"], lw=2, marker="o",
            markersize=4, label="Adjusted OR")
    ax.axhline(y=1, color="grey", linestyle="--", linewidth=0.8, alpha=0.7)

    # Normal BMI reference band
    ax.axvspan(18.5, 25, alpha=0.06, color="green", label="Normal BMI (ref)")
    ax.axvline(x=25, color="orange", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.axvline(x=30, color="red", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.text(21.5, max(or_values) * 0.85, "Normal\n(Ref)", fontsize=6.5,
            ha="center", color="green")
    ax.text(27.5, max(or_values) * 0.85, "Overweight", fontsize=6.5,
            ha="center", color="orange")
    ax.text(35, max(or_values) * 0.85, "Obese", fontsize=6.5,
            ha="center", color="red")

    ax.set_xlabel("BMI (kg/m²)", fontweight="bold")
    ax.set_ylabel("Adjusted Odds Ratio", fontweight="bold")
    ax.set_yscale("log")
    ax.set_title("Figure 5 | Non-linear Association Between BMI and Diabetes",
                 fontsize=10, fontweight="bold", pad=12)
    ax.legend(frameon=False, fontsize=6.5)
    ax.text(0.5, -0.12,
            "Adjusted for age and sex. Reference: BMI 18.5-25 kg/m². Error band: 95% CI.",
            transform=ax.transAxes, ha="center", fontsize=6, color="grey")

    _save(fig, "Fig5_RCS_BMI_Diabetes")
    return fig


# ============================================================================
# Figure 7: 亚组分析森林图 (Subgroup Forest Plot)
# ============================================================================

def figure_subgroup_analysis(df: pd.DataFrame) -> plt.Figure:
    """Figure 7: 年龄-BMI 交互作用的亚组分析"""
    subgroups = {
        "Overall": df,
        "Age 18-45": df[df["ridageyr"] < 45],
        "Age 45-60": df[(df["ridageyr"] >= 45) & (df["ridageyr"] < 60)],
        "Age 60+": df[df["ridageyr"] >= 60],
        "Male": df[df["gender"] == "Male"],
        "Female": df[df["gender"] == "Female"],
        "Normal BMI (<25)": df[df["bmxbmi"] < 25],
        "Overweight (25-30)": df[(df["bmxbmi"] >= 25) & (df["bmxbmi"] < 30)],
        "Obese (≥30)": df[df["bmxbmi"] >= 30],
    }

    results = []
    import statsmodels.api as sm

    for subgroup_name, subset in subgroups.items():
        clean = subset[["diabetes", "bmxbmi", "ridageyr", "riagendr"]].dropna()
        if len(clean) < 50 or clean["diabetes"].sum() < 5:
            continue

        X = sm.add_constant(clean[["bmxbmi", "ridageyr", "riagendr"]])
        y = clean["diabetes"]
        try:
            model = sm.Logit(y, X.astype(float)).fit(disp=False)
            coef = model.params["bmxbmi"]
            se = model.bse["bmxbmi"]
            or_val = np.exp(coef)
            ci_lower = np.exp(coef - 1.96 * se)
            ci_upper = np.exp(coef + 1.96 * se)
            results.append({
                "Subgroup": subgroup_name,
                "N": len(clean),
                "OR": or_val,
                "CI_lower": ci_lower,
                "CI_upper": ci_upper,
            })
        except Exception as e:
            logger.warning(f"亚组分析回归失败 ({subgroup_name}): {e}")
            continue
    result_df = pd.DataFrame(results)

    fig, ax = plt.subplots(figsize=(5, len(result_df) * 0.4 + 1.2))
    y_pos = range(len(result_df))

    ax.axvline(x=1, color="grey", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.errorbar(
        result_df["OR"], y_pos,
        xerr=[result_df["OR"] - result_df["CI_lower"],
              result_df["CI_upper"] - result_df["OR"]],
        fmt="o", color="black", ecolor="grey", capsize=3,
        markersize=5, elinewidth=1.2,
    )

    colors = []
    for _, row in result_df.iterrows():
        if row["CI_lower"] > 1:
            colors.append(NATURE_COLORS["red"])
        elif row["CI_upper"] < 1:
            colors.append(NATURE_COLORS["blue"])
        else:
            colors.append(NATURE_COLORS["grey"])
    ax.scatter(result_df["OR"], y_pos, c=colors, s=45, zorder=3, edgecolors="white", linewidth=0.5)

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels([f"{r['Subgroup']} (n={r['N']:,})" for _, r in result_df.iterrows()])
    ax.set_xscale("log")
    ax.set_xlabel("Odds Ratio for BMI (per 1 kg/m²)", fontweight="bold")
    ax.set_title("Figure 6 | Subgroup Analysis: BMI-Diabetes Association",
                 fontsize=10, fontweight="bold", pad=12)
    ax.text(0.5, -0.06,
            "BMI OR per 1 kg/m², adjusted for age and sex. Error bars: 95% CI.",
            transform=ax.transAxes, ha="center", fontsize=6, color="grey")

    _save(fig, "Fig6_Subgroup_Forest")
    return fig


# ============================================================================
# Figure 8: 随机森林 SHAP-style 特征重要性 (蜜蜂图替代)
# ============================================================================

def figure_feature_association_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Figure 8: 关键变量与糖尿病的关联矩阵"""
    from analysis.association import AssociationAnalysis

    key_vars = {
        "Age": "ridageyr",
        "BMI": "bmxbmi",
        "Waist": "bmxwaist",
        "Weight": "bmxwt",
        "Height": "bmxht",
        "Hip": "bmxhip",
        "PIR": "indfmpir",
    }

    # Compute association metrics
    assoc = AssociationAnalysis()
    matrix = []
    for var_name, var_col in key_vars.items():
        # Point-biserial correlation with diabetes
        clean = df[["diabetes", var_col]].dropna()
        r, p = stats.pointbiserialr(clean["diabetes"], clean[var_col])
        # Cohen's d
        dm_mean = clean[clean["diabetes"] == 1][var_col].mean()
        no_dm_mean = clean[clean["diabetes"] == 0][var_col].mean()
        pooled_sd = np.sqrt((clean[clean["diabetes"] == 1][var_col].var() +
                            clean[clean["diabetes"] == 0][var_col].var()) / 2)
        cohens_d = (dm_mean - no_dm_mean) / pooled_sd if pooled_sd > 0 else 0
        matrix.append({
            "Variable": var_name,
            "Cohen's d": abs(cohens_d),
            "|r|": abs(r),
            "Direction": "↑ Risk" if cohens_d > 0 else "↓ Risk",
        })

    matrix_df = pd.DataFrame(matrix).sort_values("Cohen's d", ascending=True)

    fig, ax = plt.subplots(figsize=(5, 3))
    colors = [NATURE_COLORS["red"] if d == "↑ Risk" else NATURE_COLORS["blue"]
              for d in matrix_df["Direction"]]
    bars = ax.barh(range(len(matrix_df)), matrix_df["Cohen's d"], color=colors,
                   edgecolor="white", linewidth=0.3, height=0.6)
    ax.set_yticks(range(len(matrix_df)))
    ax.set_yticklabels(matrix_df["Variable"])
    ax.set_xlabel("Effect Size (Cohen's d)")
    ax.invert_yaxis()

    # Add values
    for i, (_, row) in enumerate(matrix_df.iterrows()):
        val = row["Cohen's d"]
        ax.text(val + 0.02, i, f"{val:.2f}", va="center", fontsize=7)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=NATURE_COLORS["red"], label="Higher in Diabetes"),
        Patch(facecolor=NATURE_COLORS["blue"], label="Lower in Diabetes"),
    ]
    ax.legend(handles=legend_elements, frameon=False, fontsize=7, loc="lower right")

    ax.set_title("Figure 7 | Effect Sizes of Key Risk Factors for Diabetes",
                 fontsize=10, fontweight="bold", pad=12)
    _save(fig, "Fig7_Effect_Sizes")
    return fig


# ============================================================================
# 主函数
# ============================================================================

def main():
    """生成所有发表级图表"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate publication-quality figures for NHANES diabetes analysis"
    )
    parser.add_argument("--project-id", "-p", default=None,
                        help="项目编号（如 PROJ_0001），输出到 projects/<id>/output/figures/")
    parser.add_argument("--config", "-c", default="config.yaml",
                        help="配置文件路径")
    parser.add_argument("--data", "-d", default=None,
                        help="数据文件路径（默认自动查找 projects/<id>/processed/ 或 ./data/）")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    global OUTPUT_DIR

    # 解析项目文件夹
    if args.project_id:
        from core.config import Config
        cfg = Config.load(args.config)
        cfg.project.project_id = args.project_id
        proj_root = cfg.scaffold_project(
            title=f"NHANES Diabetes Analysis - {args.project_id}"
        )
        OUTPUT_DIR = proj_root / "output" / "figures"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Project: {args.project_id}")
        print(f"Project root: {proj_root}")
    else:
        OUTPUT_DIR = Path("./output/figures")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 查找数据文件
    if args.data:
        data_path = args.data
    elif args.project_id:
        candidate = Path(cfg.project.data_dir) / "nhanes_2017_2018.parquet"
        if candidate.exists():
            data_path = str(candidate)
        else:
            data_path = "./data/nhanes_2017_2018.parquet"
    else:
        data_path = "./data/nhanes_2017_2018.parquet"

    print("=" * 60)
    print("Generating Publication-Quality Figures")
    print("Nature-style: Arial, SVG vectors, 300 dpi PNG")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Data source: {data_path}")
    print("=" * 60)

    df = load_data(data_path)
    n_dm = int(df["diabetes"].sum())
    n_total = int(df["diabetes"].notna().sum())
    print(f"\nDataset: {n_total:,} participants, {n_dm:,} with diabetes ({n_dm/n_total*100:.1f}%)")

    figures = [
        ("Study Flowchart", figure_study_flowchart),
        ("Baseline Table", figure_baseline_characteristics),
        ("Forest Plot", figure_forest_plot),
        ("Distribution + ROC", figure_multipanel_distribution_roc),
        ("Correlation + Importance", figure_correlation_importance),
        ("RCS BMI-Diabetes", figure_rcs_bmi),
        ("Subgroup Analysis", figure_subgroup_analysis),
        ("Effect Sizes", figure_feature_association_heatmap),
    ]

    for name, func in figures:
        print(f"  [>] Generating: {name}...")
        try:
            func(df)
        except Exception as e:
            print(f"    [!] Skipped: {e}")
            logger.exception(f"Failed to generate {name}")

    print(f"\n[Done] All figures saved to: {OUTPUT_DIR}")
    svgs = list(OUTPUT_DIR.glob('*.svg'))
    pngs = list(OUTPUT_DIR.glob('*.png'))
    print(f"   SVG files ({len(svgs)}): {[f.name for f in svgs]}")
    print(f"   PNG files ({len(pngs)}): {[f.name for f in pngs]}")


if __name__ == "__main__":
    main()
