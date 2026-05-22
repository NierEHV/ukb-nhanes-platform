"""特征工程模块 - 衍生变量、标准化、编码转换"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

logger = logging.getLogger(__name__)


# 常见衍生变量计算公式
DERIVED_FORMULAS = {
    "bmi_category": {
        "description": "BMI 分类",
        "source": "bmi",
        "func": lambda x: pd.cut(
            x, bins=[0, 18.5, 25, 30, 100],
            labels=["underweight", "normal", "overweight", "obese"],
        ),
    },
    "waist_to_height": {
        "description": "腰围身高比",
        "source": ["waist_circumference", "height"],
        "func": lambda w, h: w / h,
    },
    "map": {
        "description": "平均动脉压",
        "source": ["systolic_bp", "diastolic_bp"],
        "func": lambda sys, dia: dia + (sys - dia) / 3,
    },
    "pulse_pressure": {
        "description": "脉压差",
        "source": ["systolic_bp", "diastolic_bp"],
        "func": lambda sys, dia: sys - dia,
    },
    "non_hdl_cholesterol": {
        "description": "非 HDL 胆固醇",
        "source": ["total_cholesterol", "hdl_cholesterol"],
        "func": lambda tc, hdl: tc - hdl,
    },
    "age_group": {
        "description": "年龄分组",
        "source": "age",
        "func": lambda x: pd.cut(
            x, bins=[0, 18, 30, 45, 60, 75, 120],
            labels=["<18", "18-29", "30-44", "45-59", "60-74", "75+"],
        ),
    },
}


class FeatureEngineer:
    """特征工程处理器"""

    def __init__(self, scaling: str = "standard"):
        self.scaling = scaling
        self._scaler = None
        self._scaled_cols: list[str] = []

    def create_derived_features(
        self, df: pd.DataFrame, formulas: dict = None
    ) -> pd.DataFrame:
        """从预定义公式创建衍生变量"""
        if formulas is None:
            formulas = DERIVED_FORMULAS

        result = df.copy()
        created = []

        for name, formula in formulas.items():
            if name in result.columns:
                continue

            source = formula["source"]
            try:
                if isinstance(source, str):
                    if source in result.columns:
                        result[name] = formula["func"](result[source])
                        created.append(name)
                elif isinstance(source, list):
                    if all(s in result.columns for s in source):
                        args = [result[s] for s in source]
                        result[name] = formula["func"](*args)
                        created.append(name)
            except Exception as e:
                logger.warning(f"  创建 {name} 失败: {e}")

        if created:
            logger.info(f"  创建衍生变量: {created}")
        return result

    def scale_features(
        self, df: pd.DataFrame, columns: list[str] = None
    ) -> pd.DataFrame:
        """标准化数值特征"""
        if self.scaling == "none":
            return df

        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
            # 排除 ID 和类别列
            exclude_patterns = ["id", "eid", "seqn"]
            columns = [c for c in columns if not any(p in c.lower() for p in exclude_patterns)]

        if not columns:
            return df

        scaler_map = {
            "standard": StandardScaler(),
            "minmax": MinMaxScaler(),
            "robust": RobustScaler(),
        }

        scaler = scaler_map.get(self.scaling)
        if scaler is None:
            logger.warning(f"不支持的缩放方法: {self.scaling}")
            return df

        result = df.copy()
        scaled_values = scaler.fit_transform(result[columns])
        result[columns] = scaled_values

        self._scaler = scaler
        self._scaled_cols = columns

        logger.info(f"  已缩放 {len(columns)} 个特征 (method={self.scaling})")
        return result

    def get_scaler(self):
        """获取已训练的 scaler"""
        return self._scaler

    def encode_categorical(
        self, df: pd.DataFrame, columns: list[str] = None, method: str = "onehot"
    ) -> pd.DataFrame:
        """编码分类变量"""
        if method == "onehot":
            return self._onehot_encode(df, columns)
        elif method == "label":
            return self._label_encode(df, columns)
        else:
            logger.warning(f"不支持的编码方法: {method}")
            return df

    def _onehot_encode(self, df: pd.DataFrame, columns: list[str] = None) -> pd.DataFrame:
        """独热编码"""
        if columns is None:
            columns = df.select_dtypes(include=["object", "category"]).columns.tolist()

        if not columns:
            return df

        return pd.get_dummies(df, columns=columns, drop_first=True)

    @staticmethod
    def _label_encode(df: pd.DataFrame, columns: list[str] = None) -> pd.DataFrame:
        """标签编码"""
        result = df.copy()
        if columns is None:
            columns = df.select_dtypes(include=["object", "category"]).columns.tolist()

        for col in columns:
            result[col] = result[col].astype("category").cat.codes

        return result
