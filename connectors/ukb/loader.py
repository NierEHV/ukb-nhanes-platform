"""UK Biobank 数据加载器

UK Biobank 数据以 CSV/TAB 格式提供，附有 HTML 编码文件。
本模块负责加载和初步处理 UKB 数据。

参考: ukbb_parser (Python), ukbflow (R), LUKB (R/Shiny)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class UKBLoader:
    """UK Biobank 数据加载器"""

    def __init__(self, data_dir: str | Path = "./data/raw/ukb"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def load_csv(path: str | Path, **kwargs) -> pd.DataFrame:
        """加载 UKB CSV 文件"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")

        logger.info(f"正在加载 UKB CSV: {path.name}")
        df = pd.read_csv(path, low_memory=False, **kwargs)
        logger.info(f"  行数: {len(df)}, 列数: {len(df.columns)}")
        return df

    @staticmethod
    def load_tab(path: str | Path, **kwargs) -> pd.DataFrame:
        """加载 UKB TAB 分隔文件"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")

        logger.info(f"正在加载 UKB TAB: {path.name}")
        df = pd.read_csv(path, sep="\t", low_memory=False, **kwargs)
        logger.info(f"  行数: {len(df)}, 列数: {len(df.columns)}")
        return df

    @staticmethod
    def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
        """标准化列名"""
        df = df.copy()
        df.columns = [col.strip().lower().replace("-", "_").replace(" ", "_") for col in df.columns]
        return df

    def load_ukb_data(
        self, path: str | Path, file_format: str = "csv"
    ) -> pd.DataFrame:
        """自动检测格式并加载 UKB 数据"""
        path = Path(path)
        if file_format == "csv":
            df = self.load_csv(path)
        elif file_format == "tab":
            df = self.load_tab(path)
        else:
            raise ValueError(f"不支持的文件格式: {file_format}")

        df = self.standardize_columns(df)
        return df

    @staticmethod
    def create_sample_data(n_rows: int = 100) -> pd.DataFrame:
        """创建模拟 UKB 数据用于测试

        生成近似真实 UKB 结构的模拟数据。
        """
        import numpy as np

        np.random.seed(42)
        data = {
            "eid": range(n_rows),
            "f.21001.0.0": np.random.normal(27.5, 5, n_rows),  # BMI
            "f.21003.0.0": np.random.normal(56, 8, n_rows),    # 年龄
            "f.31.0.0": np.random.choice([0, 1], n_rows),       # 性别
            "f.21000.0.0": np.random.choice([1, 2, 3, 4, 5], n_rows),  # 种族
            "f.20160.0.0": np.random.choice([0, 1, 2], n_rows, p=[0.5, 0.3, 0.2]),  # 吸烟
            "f.1558.0.0": np.random.choice([0, 1], n_rows, p=[0.85, 0.15]),  # 糖尿病
            "f.4080.0.0": np.random.normal(130, 20, n_rows),   # 收缩压
            "f.4079.0.0": np.random.normal(80, 12, n_rows),    # 舒张压
            "f.30750.0.0": np.random.normal(200, 40, n_rows),  # 总胆固醇
            "f.30760.0.0": np.random.normal(55, 15, n_rows),   # HDL
            "f.30780.0.0": np.random.normal(100, 25, n_rows),  # 血糖
        }
        df = pd.DataFrame(data)

        # 添加一些缺失值
        for col in df.columns:
            if col != "eid":
                mask = np.random.random(n_rows) < 0.05
                df.loc[mask, col] = np.nan

        logger.info(f"创建模拟 UKB 数据: {n_rows} 行, {len(df.columns)} 列")
        return df

    @staticmethod
    def save_sample_data(path: str | Path, n_rows: int = 100) -> Path:
        """生成并保存模拟 UKB 数据"""
        path = Path(path)
        df = UKBLoader.create_sample_data(n_rows)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logger.info(f"模拟数据已保存: {path}")
        return path
