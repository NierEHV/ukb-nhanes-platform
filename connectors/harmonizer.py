"""跨数据集变量对齐与映射

实现 UK Biobank、NHANES 和 CHARLS 之间的变量映射。
使得可以在多个数据集上运行一致的分析流程。

参考: https://github.com/suinleelab/IMPACT
https://charls.pku.edu.cn/
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


# 多数据集变量映射（核心人口学和健康变量）
# 格式: {unified_name: {"nhanes": col, "ukb": col, "charls": col, "description": desc, "type": type}}
VARIABLE_MAP = {
    # 人口学
    "age": {
        "nhanes": "ridageyr",
        "ukb": "age",
        "charls": "age",
        "description": "年龄",
        "type": "continuous",
    },
    "gender": {
        "nhanes": "riagendr",
        "ukb": "sex",
        "charls": "ba002",
        "description": "性别 (1=男, 2=女)",
        "type": "categorical",
    },
    "race": {
        "nhanes": "ridreth3",
        "ukb": "race",
        "charls": None,
        "description": "种族",
        "type": "categorical",
    },
    "education": {
        "nhanes": "dmdhedz",
        "ukb": "education",
        "charls": "ba001",
        "description": "教育水平",
        "type": "categorical",
    },
    "income": {
        "nhanes": "indfminc",
        "ukb": "income",
        "charls": None,
        "description": "家庭收入",
        "type": "categorical",
    },
    # 身体测量
    "bmi": {
        "nhanes": "bmxbmi",
        "ukb": "bmi",
        "charls": "da004",
        "description": "身体质量指数",
        "type": "continuous",
    },
    "height": {
        "nhanes": "bmxht",
        "ukb": "height",
        "charls": "da002",
        "description": "身高 (cm)",
        "type": "continuous",
    },
    "weight": {
        "nhanes": "bmxwt",
        "ukb": "weight",
        "charls": "da003",
        "description": "体重 (kg)",
        "type": "continuous",
    },
    "waist_circumference": {
        "nhanes": "bmxwaist",
        "ukb": "waist_circ",
        "charls": "da006",
        "description": "腰围 (cm)",
        "type": "continuous",
    },
    # 血压
    "systolic_bp": {
        "nhanes": "bpxsy1",
        "ukb": "systolic_bp",
        "charls": "da034",
        "description": "收缩压 (mmHg)",
        "type": "continuous",
    },
    "diastolic_bp": {
        "nhanes": "bpxdi1",
        "ukb": "diastolic_bp",
        "charls": "da035",
        "description": "舒张压 (mmHg)",
        "type": "continuous",
    },
    # 吸烟
    "smoking_status": {
        "nhanes": "smq020",
        "ukb": "smoking_status",
        "charls": "da051",
        "description": "吸烟状态",
        "type": "categorical",
    },
    # 饮酒
    "alcohol_status": {
        "nhanes": "alq101",
        "ukb": "alcohol_status",
        "charls": "da029",
        "description": "饮酒状态",
        "type": "categorical",
    },
    # 糖尿病
    "diabetes": {
        "nhanes": "diq010",
        "ukb": "diabetes",
        "charls": "da008_1",
        "description": "糖尿病诊断",
        "type": "categorical",
    },
    # 心血管疾病
    "heart_attack": {
        "nhanes": "mcq160e",
        "ukb": "heart_attack",
        "charls": "da010_1",
        "description": "心脏病史",
        "type": "categorical",
    },
    "stroke": {
        "nhanes": "mcq160f",
        "ukb": "stroke",
        "charls": "da011_1",
        "description": "中风史",
        "type": "categorical",
    },
    # 实验室
    "total_cholesterol": {
        "nhanes": "lbxtc",
        "ukb": "cholesterol",
        "charls": "bl_chol",
        "description": "总胆固醇 (mg/dL)",
        "type": "continuous",
    },
    "hdl_cholesterol": {
        "nhanes": "lbxhdl",
        "ukb": "hdl_cholesterol",
        "charls": "bl_hdl",
        "description": "HDL 胆固醇 (mg/dL)",
        "type": "continuous",
    },
    "glucose": {
        "nhanes": "lbxglu",
        "ukb": "glucose",
        "charls": "bl_glu",
        "description": "空腹血糖 (mg/dL)",
        "type": "continuous",
    },
}

# 所有支持的数据集标识
SUPPORTED_DATASETS = ["nhanes", "ukb", "charls"]


class Harmonizer:
    """跨数据集变量对齐器"""

    def __init__(self, variable_map: dict = None):
        self.variable_map = variable_map or VARIABLE_MAP

    def get_common_variables(self, datasets: list[str] = None) -> list[str]:
        """获取指定数据集共有的变量列表

        Args:
            datasets: 数据集标识列表，如 ["nhanes", "charls"]。默认为所有支持的数据集。
        """
        if datasets is None:
            datasets = SUPPORTED_DATASETS
        return [
            name for name, mapping in self.variable_map.items()
            if all(mapping.get(ds) is not None for ds in datasets)
        ]

    def harmonize_nhanes(self, df: pd.DataFrame, keep_unmapped: bool = False) -> pd.DataFrame:
        """将 NHANES DataFrame 映射到统一变量名"""
        return self._harmonize(df, "nhanes", keep_unmapped)

    def harmonize_ukb(self, df: pd.DataFrame, keep_unmapped: bool = False) -> pd.DataFrame:
        """将 UKB DataFrame 映射到统一变量名"""
        return self._harmonize(df, "ukb", keep_unmapped)

    def harmonize_charls(self, df: pd.DataFrame, keep_unmapped: bool = False) -> pd.DataFrame:
        """将 CHARLS DataFrame 映射到统一变量名

        Args:
            df: CHARLS 原始 DataFrame
            keep_unmapped: 是否保留未映射的列。默认 False，仅返回已映射的列。
        """
        return self._harmonize(df, "charls", keep_unmapped)

    def _harmonize(self, df: pd.DataFrame, dataset: str, keep_unmapped: bool = False) -> pd.DataFrame:
        """通用数据集对齐方法"""
        rename_map = {}
        for unified_name, mapping in self.variable_map.items():
            src_col = mapping.get(dataset)
            if src_col is not None and src_col in df.columns:
                rename_map[src_col] = unified_name

        result = df.rename(columns=rename_map)
        mapped_cols = [c for c in result.columns if c in rename_map.values()]
        dropped_count = len(result.columns) - len(mapped_cols)
        if dropped_count > 0:
            logger.info(f"{dataset.upper()} 对齐: {len(mapped_cols)} 列已映射, "
                        f"{dropped_count} 列未映射"
                        f"{' (已保留)' if keep_unmapped else ' (已丢弃)'}")

        if keep_unmapped:
            return result
        return result[mapped_cols]

    def get_variable_info(self, name: str) -> Optional[dict[str, Any]]:
        """获取变量信息"""
        return self.variable_map.get(name)

    def add_mapping(
        self,
        unified_name: str,
        nhanes_col: Optional[str] = None,
        ukb_col: Optional[str] = None,
        charls_col: Optional[str] = None,
        description: str = "",
        var_type: str = "continuous",
    ) -> None:
        """添加新的变量映射"""
        self.variable_map[unified_name] = {
            "nhanes": nhanes_col,
            "ukb": ukb_col,
            "charls": charls_col,
            "description": description,
            "type": var_type,
        }

    def variable_summary(self) -> pd.DataFrame:
        """生成变量映射汇总表"""
        records = []
        for name, mapping in self.variable_map.items():
            records.append({
                "unified_name": name,
                "nhanes": mapping.get("nhanes"),
                "ukb": mapping.get("ukb"),
                "charls": mapping.get("charls"),
                "type": mapping["type"],
                "description": mapping["description"],
            })
        return pd.DataFrame(records)
