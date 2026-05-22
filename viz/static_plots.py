"""静态可视化模块 - 基于 matplotlib 和 seaborn 的出版级图表"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# 全局绘图设置
matplotlib.rcParams["figure.dpi"] = 150
matplotlib.rcParams["font.size"] = 11
matplotlib.rcParams["axes.titlesize"] = 13
matplotlib.rcParams["axes.labelsize"] = 11
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Microsoft YaHei", "SimHei",
                                     "PingFang SC", "WenQuanYi Micro Hei"]
plt.rcParams["axes.unicode_minus"] = False

logger = logging.getLogger(__name__)


class StaticPlotter:
    """静态图表生成器"""

    def __init__(self, style: str = "whitegrid", palette: str = "Set2"):
        sns.set_style(style)
        self.palette = palette

    def distribution_plot(
        self,
        df: pd.DataFrame,
        column: str,
        group_col: str = None,
        title: str = None,
        save_path: str = None,
    ) -> plt.Figure:
        """绘制分布图（直方图 + KDE）"""
        fig, ax = plt.subplots(figsize=(8, 5))

        if group_col and group_col in df.columns:
            for group in df[group_col].dropna().unique():
                subset = df[df[group_col] == group][column].dropna()
                sns.kdeplot(subset, label=str(group), ax=ax, linewidth=2)
            ax.legend(title=group_col)
        else:
            sns.histplot(df[column].dropna(), kde=True, ax=ax, bins=30)

        ax.set_title(title or f"{column} Distribution")
        ax.set_xlabel(column)
        ax.set_ylabel("Frequency / Density")

        self._save(fig, save_path)
        return fig

    def correlation_heatmap(
        self,
        df: pd.DataFrame,
        columns: list[str] = None,
        title: str = "Correlation Heatmap",
        save_path: str = None,
    ) -> plt.Figure:
        """绘制相关性热图"""
        if columns:
            corr = df[columns].corr()
        else:
            corr = df.select_dtypes(include=[np.number]).corr()

        fig, ax = plt.subplots(figsize=(10, 8))
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        sns.heatmap(
            corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8},
        )
        ax.set_title(title)
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)

        self._save(fig, save_path)
        return fig

    def boxplot(
        self,
        df: pd.DataFrame,
        x_col: str,
        y_col: str,
        title: str = None,
        save_path: str = None,
    ) -> plt.Figure:
        """绘制箱线图"""
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(data=df, x=x_col, y=y_col, palette=self.palette, ax=ax)
        ax.set_title(title or f"{y_col} by {x_col}")
        plt.xticks(rotation=45, ha="right")

        self._save(fig, save_path)
        return fig

    def survival_curve_plot(
        self,
        km_df: pd.DataFrame,
        time_col: str = "time",
        surv_col: str = "survival",
        group_col: str = None,
        title: str = "Kaplan-Meier Survival Curve",
        save_path: str = None,
    ) -> plt.Figure:
        """绘制 Kaplan-Meier 生存曲线"""
        fig, ax = plt.subplots(figsize=(8, 6))

        if group_col and group_col in km_df.columns:
            for group in km_df[group_col].unique():
                group_data = km_df[km_df[group_col] == group]
                ax.step(group_data[time_col], group_data[surv_col],
                        where="post", label=str(group), linewidth=2)
            ax.legend(title=group_col)
        else:
            ax.step(km_df[time_col], km_df[surv_col], where="post",
                    color="steelblue", linewidth=2)

        ax.set_xlabel("Time")
        ax.set_ylabel("Survival Probability")
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)

        self._save(fig, save_path)
        return fig

    def forest_plot(
        self,
        coef_df: pd.DataFrame,
        var_col: str = "variable",
        hr_col: str = "hr",
        ci_lower: str = "ci_lower",
        ci_upper: str = "ci_upper",
        title: str = "Forest Plot",
        save_path: str = None,
    ) -> plt.Figure:
        """绘制森林图（用于 Cox 回归结果展示）"""
        df = coef_df.copy()
        df = df.sort_values(hr_col)
        y_pos = range(len(df))

        fig, ax = plt.subplots(figsize=(8, max(4, len(df) * 0.4)))

        ax.axvline(x=1, color="gray", linestyle="--", alpha=0.7)
        ax.errorbar(
            df[hr_col], y_pos,
            xerr=[df[hr_col] - df[ci_lower], df[ci_upper] - df[hr_col]],
            fmt="o", color="steelblue", ecolor="gray", capsize=3,
        )
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(df[var_col])
        ax.set_xscale("log")
        ax.set_xlabel("Hazard Ratio (95% CI)")
        ax.set_title(title)

        self._save(fig, save_path)
        return fig

    def missing_pattern(
        self,
        df: pd.DataFrame,
        title: str = "Missing Data Pattern",
        save_path: str = None,
    ) -> plt.Figure:
        """绘制缺失值模式图"""
        fig, ax = plt.subplots(figsize=(10, 6))
        missing = df.isna()
        sns.heatmap(
            missing,
            cbar=False, yticklabels=False,
            cmap=["white", "black"],
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Variables")
        ax.set_ylabel("Samples")

        self._save(fig, save_path)
        return fig

    def roc_curve_plot(
        self,
        fpr: np.ndarray,
        tpr: np.ndarray,
        auc: float,
        title: str = "ROC Curve",
        save_path: str = None,
    ) -> plt.Figure:
        """绘制 ROC 曲线"""
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot(fpr, tpr, color="darkorange", lw=2,
                label=f"ROC (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
        ax.set_xlabel("False Positive Rate (1 - Specificity)")
        ax.set_ylabel("True Positive Rate (Sensitivity)")
        ax.set_title(title)
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)

        self._save(fig, save_path)
        return fig

    @staticmethod
    def _save(fig: plt.Figure, save_path: str = None) -> None:
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"图表已保存: {save_path}")

    @staticmethod
    def close_all() -> None:
        plt.close("all")
