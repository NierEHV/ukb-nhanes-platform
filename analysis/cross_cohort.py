"""跨数据库联合分析模块 — 多队列meta分析 + 森林图

支持 NHANES、UKB、CHARLS 等个体级数据的跨库联合分析。
使用逆方差加权(固定效应)和 DerSimonian-Laird(随机效应)进行 meta 汇总。
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from analysis.association import AssociationAnalysis
from analysis.survival import SurvivalAnalysis

logger = logging.getLogger(__name__)


class CrossCohortAnalysis:
    """跨数据库联合分析器

    对多个已 harmonize 的数据集执行同一分析，并用 meta 方法汇总结果。

    Usage::

        cca = CrossCohortAnalysis({"NHANES": df_n, "UKB": df_u, "CHARLS": df_c})
        table1 = cca.table_one(["age", "bmi", "diabetes"])
        meta = cca.meta_logistic("diabetes", ["age", "bmi", "smoking_status"])
        fig = CrossCohortAnalysis.forest_plot(meta, title="Diabetes Risk Factors")
    """

    def __init__(self, datasets: dict[str, pd.DataFrame]):
        self.datasets = datasets
        self._assoc = AssociationAnalysis()

    # ---- Table 1 --------------------------------------------------------

    def table_one(
        self, variables: list[str], group_col: str = None
    ) -> pd.DataFrame:
        """多库基线特征表。

        每个变量在每个数据库中的均值±SD 或 n(%)，最后一列为跨库汇总。
        """
        records = []
        for var in variables:
            row = {"variable": var}
            all_vals = []
            for db_name, df in self.datasets.items():
                if var not in df.columns:
                    row[db_name] = "—"
                    continue
                series = df[var].dropna()
                all_vals.append(series)
                if pd.api.types.is_numeric_dtype(series):
                    row[db_name] = f"{series.mean():.1f} ± {series.std():.1f}"
                else:
                    top = series.value_counts().index[0]
                    pct = series.value_counts().iloc[0] / len(series) * 100
                    row[db_name] = f"{top} ({pct:.0f}%)"
            records.append(row)
        return pd.DataFrame(records)

    # ---- Meta-analysis ---------------------------------------------------

    def meta_logistic(
        self, outcome: str, predictors: list[str],
    ) -> pd.DataFrame:
        """跨库逻辑回归 meta 分析。

        Returns:
            DataFrame with columns: variable, db, or, ci_lower, ci_upper, p_value
            最后一行 per variable 为 pooled (固定效应 + 随机效应).
        """
        return self._meta_regression("logistic", outcome, predictors)

    def meta_cox(
        self, time_col: str, event_col: str, predictors: list[str],
    ) -> pd.DataFrame:
        """跨库 Cox 回归 meta 分析。"""
        surv = SurvivalAnalysis(use_r=False)
        results = []
        for db_name, df in self.datasets.items():
            try:
                cox_df = surv.cox_ph(df, time_col, event_col, predictors)
                cox_df["db"] = db_name
                results.append(cox_df)
            except Exception as e:
                logger.warning(f"{db_name} Cox 失败: {e}")

        if not results:
            raise ValueError("所有数据库的 Cox 回归均失败")

        combined = pd.concat(results, ignore_index=True)
        pooled = self._pool_estimates(combined, "hr")
        return pd.concat([combined, pooled], ignore_index=True)

    def _meta_regression(
        self, method: str, outcome: str, predictors: list[str],
    ) -> pd.DataFrame:
        results = []
        for db_name, df in self.datasets.items():
            if outcome not in df.columns:
                logger.warning(f"{db_name} 缺少结局变量 '{outcome}'，跳过")
                continue
            try:
                if method == "logistic":
                    res = self._assoc.logistic_regression(df, outcome, predictors)
                else:
                    raise ValueError(f"不支持的方法: {method}")
                res["db"] = db_name
                results.append(res)
            except Exception as e:
                logger.warning(f"{db_name} {method} 回归失败: {e}")

        if not results:
            raise ValueError("所有数据库的回归分析均失败")

        combined = pd.concat(results, ignore_index=True)
        pooled = self._pool_estimates(combined, effect_col="or")
        return pd.concat([combined, pooled], ignore_index=True)

    @staticmethod
    def _pool_estimates(
        per_db: pd.DataFrame, effect_col: str = "or",
    ) -> pd.DataFrame:
        """对每个变量的跨库估计进行 meta 汇总（固定 + 随机效应）。

        DerSimonian-Laird 随机效应估计 τ²。
        """
        se_col = "se"
        var_col = "variable"

        records = []
        for var in per_db[var_col].unique():
            subset = per_db[per_db[var_col] == var].dropna(subset=[effect_col, se_col])
            if len(subset) < 2:
                continue

            betas = np.log(subset[effect_col].values)
            ses = subset[se_col].values
            w_fixed = 1.0 / ses ** 2

            # 固定效应
            pooled = np.sum(w_fixed * betas) / np.sum(w_fixed)
            se_pooled_fixed = np.sqrt(1.0 / np.sum(w_fixed))

            # 异质性检验 (Cochran's Q)
            Q = np.sum(w_fixed * (betas - pooled) ** 2)
            k = len(subset)
            I2 = max(0.0, (Q - (k - 1)) / Q * 100) if Q > 0 else 0.0

            # DerSimonian-Laird τ²
            c = np.sum(w_fixed) - np.sum(w_fixed ** 2) / np.sum(w_fixed)
            tau2 = max(0.0, (Q - (k - 1)) / c) if c > 0 else 0.0

            # 随机效应
            w_random = 1.0 / (ses ** 2 + tau2)
            pooled_random = np.sum(w_random * betas) / np.sum(w_random)
            se_pooled_random = np.sqrt(1.0 / np.sum(w_random))

            for effect_label, pooled_eff, se_pooled in [
                ("pooled_fixed", pooled, se_pooled_fixed),
                ("pooled_random", pooled_random, se_pooled_random),
            ]:
                hr_pooled = np.exp(pooled_eff)
                records.append({
                    var_col: var,
                    "db": effect_label,
                    effect_col: round(hr_pooled, 4),
                    "ci_lower": round(np.exp(pooled_eff - 1.96 * se_pooled), 4),
                    "ci_upper": round(np.exp(pooled_eff + 1.96 * se_pooled), 4),
                    "se": round(se_pooled, 4),
                    "p_value": round(2 * (1 - _norm_cdf(abs(pooled_eff / se_pooled))), 4),
                    "n_studies": k,
                    "I2": round(I2, 1),
                    "Q": round(Q, 2),
                    "tau2": round(tau2, 4),
                })

        return pd.DataFrame(records)

    # ---- Forest Plot ----------------------------------------------------

    # Nature 期刊 matplotlib rcParams
    _NATURE_RC = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "lines.linewidth": 1.2, "axes.spines.top": False, "axes.spines.right": False,
    }

    @staticmethod
    def forest_plot(
        meta_df: pd.DataFrame,
        var_col: str = "variable",
        effect_col: str = "or",
        ci_lower: str = "ci_lower",
        ci_upper: str = "ci_upper",
        db_col: str = "db",
        title: str = "",
        figsize: tuple = None,
        save_path: str = None,
    ) -> plt.Figure:
        """跨数据库森林图 — Nature 期刊标准。

        逆方差加权 meta 分析森林图，多库效应量 + pooled 汇总。
        """
        df = meta_df.copy()
        for col in [var_col, effect_col, ci_lower, ci_upper, db_col]:
            if col not in df.columns:
                raise ValueError(f"森林图需要列 '{col}'，但 meta_df 中不存在")
        if df.empty:
            raise ValueError("meta_df 为空，无法生成森林图")
        variables = [v for v in df[var_col].unique() if not str(v).startswith("pooled")]
        pooled = df[df[var_col].str.startswith("pooled", na=False)]

        # 构建行：per-db + pooled rows
        rows, row_labels, row_colors = [], [], []
        for var in variables:
            subsets = df[df[var_col] == var]
            for _, r in subsets.iterrows():
                rows.append(r)
                row_labels.append(f"{r[db_col]}")
                row_colors.append("#555555")
            for _, pr in pooled[pooled[var_col] == var].iterrows():
                rows.append(pr)
                label = {"pooled_fixed": "◆ Fixed", "pooled_random": "◆ Random"}.get(
                    pr[db_col], pr[db_col])
                row_labels.append(label)
                row_colors.append("#1a1a1a")

        n_rows = len(rows)
        if n_rows == 0:
            raise ValueError("meta_df 中无可用数据行")

        with plt.rc_context(CrossCohortAnalysis._NATURE_RC):
            fig, ax = plt.subplots(
                figsize=figsize or (9, max(3.5, n_rows * 0.38)),
            )
            fig.subplots_adjust(left=0.28, right=0.95, top=0.93, bottom=0.08)

            y_positions = list(range(n_rows - 1, -1, -1))
            xs = [r[effect_col] for r in rows]
            xerr_low = [r[effect_col] - r[ci_lower] for r in rows]
            xerr_high = [r[ci_upper] - r[effect_col] for r in rows]

            ax.axvline(x=1, color="#999999", linewidth=0.8, linestyle="--")

            for i, (x, lo, hi, y, color) in enumerate(
                zip(xs, xerr_low, xerr_high, y_positions, row_colors)
            ):
                is_pooled = "pooled" in str(rows[i].get(db_col, "")) or "◆" in row_labels[i]
                marker = "D" if is_pooled else "o"
                size = 36 if is_pooled else 28
                lw = 1.6 if is_pooled else 1.2
                ax.errorbar(
                    x, y, xerr=[[lo], [hi]],
                    fmt=marker, color=color, ecolor="#999999",
                    capsize=2.5, markersize=size ** 0.5, linewidth=lw, elinewidth=lw,
                )

            ax.set_yticks(y_positions)
            ax.set_yticklabels(row_labels)
            ax.set_xscale("log")
            ax.set_xlabel("Effect Size (95% CI)")
            if title:
                ax.set_title(title, fontweight="bold")

            # 变量分组标注（右侧轴）
            var_boundaries = {}
            for label, y in zip(row_labels, y_positions):
                for var in variables:
                    if var in label or label.startswith("◆"):
                        var_boundaries.setdefault(var, []).append(y)

            ax2 = ax.twinx()
            ax2.set_ylim(ax.get_ylim())
            ax2.set_yticks([np.mean(ys) for ys in var_boundaries.values()])
            ax2.set_yticklabels(var_boundaries.keys(), fontweight="bold")
            ax2.tick_params(length=0)

            # 变量组间分隔线
            for i, (_, ys) in enumerate(var_boundaries.items()):
                if i < len(var_boundaries) - 1:
                    ax.axhline(y=min(ys) - 0.6, color="#dddddd", linewidth=0.5)

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)

            if save_path:
                for fmt in [".png", ".svg"]:
                    p = save_path.replace(".png", fmt) if save_path.endswith(".png") else save_path + fmt
                    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
                logger.info(f"森林图已保存: {save_path} (.png + .svg)")

        return fig


def _norm_cdf(x: float) -> float:
    """标准正态 CDF 近似（避免 scipy 导入）。"""
    return 0.5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
