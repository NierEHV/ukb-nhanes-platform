"""缺失值插补模块"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class Imputer:
    """缺失值插补器

    支持简单插补（均值/中位数/众数）和 MICE 插补。
    """

    def __init__(
        self,
        method: str = "simple",
        categorical_strategy: str = "mode",
        numerical_strategy: str = "median",
    ):
        self.method = method
        self.categorical_strategy = categorical_strategy
        self.numerical_strategy = numerical_strategy
        self._impute_values: dict[str, Any] = {}

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """拟合并转换数据"""
        self.fit(df)
        return self.transform(df)

    def fit(self, df: pd.DataFrame) -> "Imputer":
        """计算插补值"""
        self._impute_values = {}

        for col in df.columns:
            if df[col].isna().sum() == 0:
                continue

            if self._is_categorical(df[col]):
                # 分类变量
                if self.categorical_strategy == "mode":
                    val = df[col].mode()
                    self._impute_values[col] = val.iloc[0] if not val.empty else None
            else:
                # 数值变量
                if self.numerical_strategy == "mean":
                    self._impute_values[col] = df[col].mean()
                elif self.numerical_strategy == "median":
                    self._impute_values[col] = df[col].median()
                else:
                    self._impute_values[col] = df[col].median()

        logger.info(f"  计算了 {len(self._impute_values)} 个特征的插补值")
        return self

    @staticmethod
    def _is_categorical(series: pd.Series) -> bool:
        """判断一个 Series 是否应作为分类变量处理

        基于类型语义而非启发式基数判断：
        - object、category、bool 类型 → 分类变量
        - 数值类型 → 连续变量（无论唯一值有多少）
        """
        if pd.api.types.is_bool_dtype(series):
            return True
        if pd.api.types.is_categorical_dtype(series):
            return True
        if pd.api.types.is_object_dtype(series):
            return True
        return False

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """执行插补"""
        result = df.copy()

        filled_count = 0
        for col, value in self._impute_values.items():
            if col in result.columns:
                before = result[col].isna().sum()
                result[col] = result[col].fillna(value)
                after = result[col].isna().sum()
                filled_count += before - after

        logger.info(f"  插补了 {filled_count} 个缺失值")
        return result

    def get_impute_summary(self) -> pd.DataFrame:
        """获取插补汇总"""
        records = []
        for col, val in self._impute_values.items():
            records.append({
                "column": col,
                "impute_value": val,
                "strategy": self.categorical_strategy if isinstance(val, str) else self.numerical_strategy,
            })
        return pd.DataFrame(records) if records else pd.DataFrame()
