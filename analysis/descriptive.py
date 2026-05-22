"""描述性统计分析模块

生成数据集的描述性统计表，支持按分组变量分层分析。
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DescriptiveAnalysis:
    """描述性统计分析器"""

    def __init__(self, include_missing: bool = True):
        self.include_missing = include_missing

    def summarize(self, df: pd.DataFrame, group_col: str = None) -> pd.DataFrame:
        """生成描述性统计汇总

        Args:
            df: 输入 DataFrame
            group_col: 分组列名

        Returns:
            描述性统计表
        """
        if group_col and group_col in df.columns:
            return self._summarize_by_group(df, group_col)
        return self._summarize_all(df)

    def _summarize_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """生成全体描述性统计"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns

        records = []

        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) == 0:
                continue
            records.append({
                "variable": col,
                "type": "numeric",
                "n": int(df[col].notna().sum()),
                "missing": df[col].isna().sum(),
                "missing_pct": round(df[col].isna().mean() * 100, 1),
                "mean": round(series.mean(), 2),
                "sd": round(series.std(), 2),
                "min": round(series.min(), 2),
                "q25": round(series.quantile(0.25), 2),
                "median": round(series.median(), 2),
                "q75": round(series.quantile(0.75), 2),
                "max": round(series.max(), 2),
            })

        for col in categorical_cols:
            value_counts = df[col].value_counts()
            records.append({
                "variable": col,
                "type": "categorical",
                "n": int(df[col].notna().sum()),
                "missing": df[col].isna().sum(),
                "missing_pct": round(df[col].isna().mean() * 100, 1),
                "mean": None,
                "sd": None,
                "min": None,
                "q25": None,
                "median": None,
                "q75": None,
                "max": None,
                "categories": len(value_counts),
                "top_category": value_counts.index[0] if not value_counts.empty else None,
            })

        result = pd.DataFrame(records)
        logger.info(f"描述性统计: {len(result)} 个变量")
        return result

    def _summarize_by_group(self, df: pd.DataFrame, group_col: str) -> pd.DataFrame:
        """按分组生成描述性统计"""
        groups = df[group_col].dropna().unique()
        all_records = []

        for group in sorted(groups):
            group_df = df[df[group_col] == group]
            summary = self._summarize_all(group_df)
            summary.insert(0, group_col, str(group))
            all_records.append(summary)

        return pd.concat(all_records, ignore_index=True)

    @staticmethod
    def frequency_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
        """生成频率表"""
        if col not in df.columns:
            raise ValueError(f"列不存在: {col}")

        freq = df[col].value_counts(dropna=False).reset_index()
        freq.columns = [col, "count"]
        freq["percent"] = round(freq["count"] / len(df) * 100, 1)
        freq["cumulative_pct"] = round(freq["percent"].cumsum(), 1)
        return freq

    @staticmethod
    def cross_tabulation(
        df: pd.DataFrame, row_col: str, col_col: str
    ) -> pd.DataFrame:
        """生成交叉列联表"""
        return pd.crosstab(df[row_col], df[col_col], margins=True, margins_name="Total")
