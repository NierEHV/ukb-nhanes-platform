"""NHANES XPT 文件解析器 - 将 SAS XPT 转为 Pandas DataFrame

NHANES 原始数据以 SAS Transport (XPT) 格式发布。
本模块负责解析 XPT 文件并转换为可分析的格式。

参考: nhanesA (R) 的数据处理逻辑
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class NHANESParser:
    """NHANES XPT 文件解析器"""

    # 常见的数据类型映射
    DATA_TYPES = {
        "DEMO": "demographic",
        "DIQ": "diabetes",
        "BPQ": "blood_pressure",
        "BMX": "body_measures",
        "MCQ": "medical_conditions",
        "SMQ": "smoking",
        "ALQ": "alcohol",
        "LAB": "laboratory",
        "DR1TOT": "dietary_day1",
        "DR2TOT": "dietary_day2",
    }

    @staticmethod
    def parse_xpt(file_path: str | Path) -> pd.DataFrame:
        """解析单个 XPT 文件为 DataFrame"""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        logger.info(f"正在解析: {file_path.name}")
        df = pd.read_sas(file_path, encoding="utf-8", format="xport")
        logger.info(f"  行数: {len(df)}, 列数: {len(df.columns)}")
        return df

    @staticmethod
    def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
        """标准化列名（统一小写）"""
        df = df.copy()
        df.columns = [col.lower().strip() for col in df.columns]
        return df

    @staticmethod
    def get_data_type(component: str) -> str:
        """获取组件对应的数据类型描述"""
        return NHANESParser.DATA_TYPES.get(component, component)

    @staticmethod
    def parse_cycle(cycle_dir: str | Path, components: list[str] = None) -> dict[str, pd.DataFrame]:
        """解析指定目录下的所有 XPT 文件

        Args:
            cycle_dir: 包含 XPT 文件的目录路径
            components: 要解析的组件列表，None 则解析所有

        Returns:
            {组件名: DataFrame} 的字典
        """
        cycle_dir = Path(cycle_dir)
        if not cycle_dir.exists():
            raise FileNotFoundError(f"目录不存在: {cycle_dir}")

        results = {}
        for xpt_file in sorted(cycle_dir.glob("*.xpt")):
            if components:
                # 检查文件名是否匹配任一组件
                if not any(comp.lower() in xpt_file.stem.lower() for comp in components):
                    continue

            component_name = xpt_file.stem
            df = NHANESParser.parse_xpt(xpt_file)
            df = NHANESParser.standardize_columns(df)
            results[component_name] = df

        return results

    @staticmethod
    def get_data_dict(df: pd.DataFrame) -> pd.DataFrame:
        """生成数据字典（列名、类型、缺失率、样本值）"""
        records = []
        for col in df.columns:
            missing_rate = df[col].isna().mean()
            sample_values = df[col].dropna().unique()[:5].tolist()
            records.append({
                "column": col,
                "dtype": str(df[col].dtype),
                "missing_rate": round(missing_rate, 4),
                "unique_values": int(df[col].nunique()),
                "sample_values": sample_values,
            })
        return pd.DataFrame(records)

    @staticmethod
    def merge_components(
        components: dict[str, pd.DataFrame], on: str = "seqn"
    ) -> pd.DataFrame:
        """合并多个组件为一个宽表

        NHANES 各组件通过 seqn (sequence number) 关联。
        """
        merged = None
        for name, df in components.items():
            if merged is None:
                merged = df
            else:
                if on in df.columns and on in merged.columns:
                    merged = merged.merge(df, on=on, how="outer", suffixes=("", f"_{name}"))
                else:
                    logger.warning(f"组件 {name} 缺少关联键 {on}，跳过合并")
        return merged

    @staticmethod
    def save_as_parquet(
        df: pd.DataFrame, output_path: str | Path
    ) -> Path:
        """保存为 Parquet 格式（高效列式存储）"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        logger.info(f"Parquet 已保存: {output_path}")
        return output_path

    @staticmethod
    def get_cycle_from_filename(stem: str) -> str:
        """从文件名推断 NHANES 周期

        NHANES 命名习惯: COMPONENT_LETTER.xpt, 其中
        J=2017-2018, I=2015-2016, H=2013-2014, G=2011-2012
        """
        letter_suffix = stem.split("_")[-1] if "_" in stem else ""
        cycle_map = {
            "J": "2017-2018",
            "I": "2015-2016",
            "H": "2013-2014",
            "G": "2011-2012",
            "F": "2009-2010",
            "E": "2007-2008",
            "D": "2005-2006",
            "C": "2003-2004",
            "B": "2001-2002",
            "A": "1999-2000",
        }
        return cycle_map.get(letter_suffix, "unknown")
