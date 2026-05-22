"""数据清洗模块 - 处理缺失值、异常值、重复数据"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataCleaner:
    """数据清洗器"""

    def __init__(
        self,
        drop_duplicates: bool = True,
        handle_missing: bool = True,
        missing_threshold: float = 0.5,
        outlier_method: str = "iqr",
        outlier_threshold: float = 3.0,
    ):
        self.drop_duplicates = drop_duplicates
        self.handle_missing = handle_missing
        self.missing_threshold = missing_threshold
        self.outlier_method = outlier_method
        self.outlier_threshold = outlier_threshold
        self._cleaning_log: list[dict] = []

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """执行完整清洗流程"""
        self._cleaning_log = []
        result = df.copy()

        result = self._remove_duplicates(result)
        result = self._handle_missing(result)
        result = self._handle_outliers(result)

        return result

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.drop_duplicates:
            return df

        before = len(df)
        df = df.drop_duplicates()
        after = len(df)
        removed = before - after
        if removed > 0:
            self._cleaning_log.append({
                "step": "remove_duplicates",
                "removed": removed,
            })
            logger.info(f"  删除重复行: {removed}")
        return df

    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.handle_missing:
            return df

        before = len(df.columns)
        # 删除缺失率超过阈值的列
        high_missing = []
        for col in df.columns:
            rate = df[col].isna().mean()
            if rate > self.missing_threshold:
                high_missing.append(col)

        if high_missing:
            df = df.drop(columns=high_missing)
            self._cleaning_log.append({
                "step": "drop_high_missing",
                "columns": high_missing,
            })
            logger.info(f"  删除高缺失列 ({self.missing_threshold*100:.0f}%): {high_missing}")

        return df

    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.outlier_method == "none":
            return df

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outlier_count = 0

        for col in numeric_cols:
            if df[col].isna().all():
                continue

            # 跳过低基数离散型列（如编码的类别变量），避免 IQR=0 误判
            unique_vals = df[col].dropna().unique()
            if len(unique_vals) <= 5:
                continue

            if self.outlier_method == "iqr":
                q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
                iqr = q3 - q1
                if iqr == 0:
                    continue
                lower = q1 - self.outlier_threshold * iqr
                upper = q3 + self.outlier_threshold * iqr
                mask = (df[col] < lower) | (df[col] > upper)
                n_outliers = mask.sum()
                if n_outliers > 0:
                    df.loc[mask, col] = np.nan
                    outlier_count += n_outliers

            elif self.outlier_method == "zscore":
                std = df[col].std()
                if std == 0 or pd.isna(std):
                    continue
                zscores = np.abs((df[col] - df[col].mean()) / std)
                mask = zscores > self.outlier_threshold
                n_outliers = mask.sum()
                if n_outliers > 0:
                    df.loc[mask, col] = np.nan
                    outlier_count += n_outliers

        if outlier_count > 0:
            self._cleaning_log.append({
                "step": "outlier_removal",
                "method": self.outlier_method,
                "count": outlier_count,
            })
            logger.info(f"  异常值标记为缺失 ({self.outlier_method}): {outlier_count}")

        return df

    def get_cleaning_report(self) -> pd.DataFrame:
        """获取清洗报告"""
        return pd.DataFrame(self._cleaning_log) if self._cleaning_log else pd.DataFrame()
