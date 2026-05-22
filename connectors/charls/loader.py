"""CHARLS 数据加载器

CHARLS (China Health and Retirement Longitudinal Study) 中国健康与养老追踪调查
数据以 Stata .dta 格式分发，按波次 (wave) 组织。

波次:
  - 2011: 全国基线调查 (Wave 1)
  - 2013: 第一次追访 (Wave 2)
  - 2015: 第二次追访 (Wave 3)
  - 2018: 第三次追访 (Wave 4)
  - 2020: 第四次追访 (Wave 5)

每波包含多个模块: 人口学、健康状况、体格检查、血检等

参考: https://charls.pku.edu.cn/
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# CHARLS 波次信息
CHARLS_WAVES = {
    "2011": {"name": "Wave 1 (Baseline)", "label": "baseline"},
    "2013": {"name": "Wave 2", "label": "wave2"},
    "2015": {"name": "Wave 3", "label": "wave3"},
    "2018": {"name": "Wave 4", "label": "wave4"},
    "2020": {"name": "Wave 5", "label": "wave5"},
}

# CHARLS 核心变量 → 统一名称映射
# CHARLS 变量命名: 两字母前缀(模块) + 数字编号
CHARLS_VARIABLE_MAP = {
    # 人口学 (Demographics module - ba)
    "gender": {
        "charls": "ba002",
        "description": "性别 (1=男, 2=女)",
        "type": "categorical",
        "module": "demographics",
    },
    "birth_year": {
        "charls": "ba004_1",
        "description": "出生年份",
        "type": "continuous",
        "module": "demographics",
    },
    "education": {
        "charls": "ba001",
        "description": "教育水平 (1-11)",
        "type": "categorical",
        "module": "demographics",
    },
    "marital_status": {
        "charls": "ba011",
        "description": "婚姻状态",
        "type": "categorical",
        "module": "demographics",
    },
    "residence": {
        "charls": "bb000",
        "description": "城乡分类 (1=城市, 2=农村)",
        "type": "categorical",
        "module": "demographics",
    },
    # 身体测量 (Physical measures module - da)
    "height": {
        "charls": "da002",
        "description": "身高 (cm)",
        "type": "continuous",
        "module": "physical_measures",
    },
    "weight": {
        "charls": "da003",
        "description": "体重 (kg)",
        "type": "continuous",
        "module": "physical_measures",
    },
    "bmi": {
        "charls": "da004",
        "description": "身体质量指数",
        "type": "continuous",
        "module": "physical_measures",
    },
    "waist_circumference": {
        "charls": "da006",
        "description": "腰围 (cm)",
        "type": "continuous",
        "module": "physical_measures",
    },
    # 血压 (Blood pressure module - da)
    "systolic_bp": {
        "charls": "da034",
        "description": "收缩压 (mmHg)",
        "type": "continuous",
        "module": "health_status",
    },
    "diastolic_bp": {
        "charls": "da035",
        "description": "舒张压 (mmHg)",
        "type": "continuous",
        "module": "health_status",
    },
    "pulse": {
        "charls": "da036",
        "description": "脉搏 (次/分)",
        "type": "continuous",
        "module": "health_status",
    },
    # 吸烟饮酒 (Health behaviors)
    "smoking_status": {
        "charls": "da051",
        "description": "吸烟状态 (1=吸烟, 2=已戒, 3=从不)",
        "type": "categorical",
        "module": "health_status",
    },
    "alcohol_status": {
        "charls": "da029",
        "description": "饮酒频率",
        "type": "categorical",
        "module": "health_status",
    },
    # 慢性病史 (Disease history)
    "hypertension": {
        "charls": "da007_1",
        "description": "高血压诊断史 (1=是)",
        "type": "categorical",
        "module": "health_status",
    },
    "diabetes": {
        "charls": "da008_1",
        "description": "糖尿病诊断史 (1=是)",
        "type": "categorical",
        "module": "health_status",
    },
    "heart_disease": {
        "charls": "da010_1",
        "description": "心脏病诊断史 (1=是)",
        "type": "categorical",
        "module": "health_status",
    },
    "stroke": {
        "charls": "da011_1",
        "description": "中风诊断史 (1=是)",
        "type": "categorical",
        "module": "health_status",
    },
    # 血检指标 (Blood biomarkers)
    "total_cholesterol": {
        "charls": "bl_chol",
        "description": "总胆固醇 (mg/dL)",
        "type": "continuous",
        "module": "blood_biomarkers",
    },
    "hdl_cholesterol": {
        "charls": "bl_hdl",
        "description": "HDL 胆固醇 (mg/dL)",
        "type": "continuous",
        "module": "blood_biomarkers",
    },
    "glucose": {
        "charls": "bl_glu",
        "description": "空腹血糖 (mg/dL)",
        "type": "continuous",
        "module": "blood_biomarkers",
    },
    "hba1c": {
        "charls": "bl_hba1c",
        "description": "糖化血红蛋白 (%)",
        "type": "continuous",
        "module": "blood_biomarkers",
    },
    "crp": {
        "charls": "bl_crp",
        "description": "C反应蛋白 (mg/L)",
        "type": "continuous",
        "module": "blood_biomarkers",
    },
}


class CHARLSLoader:
    """CHARLS 数据加载器"""

    def __init__(self, data_dir: str | Path = "./data/raw/charls"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def get_available_waves(self) -> list[str]:
        """返回支持的 CHARLS 波次列表"""
        return list(CHARLS_WAVES.keys())

    @staticmethod
    def load_dta(path: str | Path, **kwargs) -> pd.DataFrame:
        """加载 Stata .dta 文件为 DataFrame"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")

        logger.info(f"正在加载 CHARLS DTA: {path.name}")
        df = pd.read_stata(path, **kwargs)
        logger.info(f"  行数: {len(df)}, 列数: {len(df.columns)}")
        return df

    @staticmethod
    def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
        """标准化列名为小写"""
        df = df.copy()
        df.columns = [str(col).strip().lower() for col in df.columns]
        return df

    @staticmethod
    def get_variable_map() -> dict:
        """返回 CHARLS → 统一名称的变量映射表"""
        return CHARLS_VARIABLE_MAP

    @staticmethod
    def create_sample_data(n_rows: int = 200) -> pd.DataFrame:
        """创建模拟 CHARLS 数据用于测试

        生成近似真实 CHARLS 结构的模拟数据，包含核心人口学、
        体格测量和生化指标变量。
        """
        import numpy as np

        np.random.seed(42)
        data = {
            # ID
            "ID": np.arange(n_rows),
            "householdid": np.repeat(np.arange(n_rows // 2), 2)[:n_rows],
            "communityid": np.random.randint(1, 50, n_rows),
            # Demographics
            "ba002": np.random.choice([1, 2], n_rows, p=[0.48, 0.52]),  # gender
            "ba004_1": np.random.choice(
                list(range(1925, 1975)), n_rows
            ),  # birth year
            "ba001": np.random.choice(range(1, 12), n_rows),  # education
            "ba011": np.random.choice([1, 2, 3, 4, 5], n_rows),  # marital
            "bb000": np.random.choice([1, 2], n_rows, p=[0.4, 0.6]),  # urban/rural
            # Physical measures
            "da002": np.random.normal(162, 9, n_rows),  # height cm
            "da003": np.random.normal(63, 12, n_rows),  # weight kg
            "da004": np.random.normal(24, 4, n_rows),  # BMI
            "da006": np.random.normal(85, 12, n_rows),  # waist cm
            # Blood pressure
            "da034": np.random.normal(130, 22, n_rows),  # systolic
            "da035": np.random.normal(78, 13, n_rows),  # diastolic
            "da036": np.random.normal(72, 10, n_rows),  # pulse
            # Health behaviors
            "da051": np.random.choice([1, 2, 3], n_rows, p=[0.3, 0.15, 0.55]),  # smoking
            "da029": np.random.choice(
                [1, 2, 3, 4, 5], n_rows, p=[0.35, 0.2, 0.2, 0.15, 0.1]
            ),  # alcohol
            # Disease history (1=yes, 0=no or NaN)
            "da007_1": np.random.choice([0, 1], n_rows, p=[0.75, 0.25]),  # hypertension
            "da008_1": np.random.choice([0, 1], n_rows, p=[0.9, 0.1]),  # diabetes
            "da010_1": np.random.choice([0, 1], n_rows, p=[0.88, 0.12]),  # heart
            "da011_1": np.random.choice([0, 1], n_rows, p=[0.94, 0.06]),  # stroke
            # Blood biomarkers
            "bl_chol": np.random.normal(195, 40, n_rows),  # cholesterol
            "bl_hdl": np.random.normal(52, 16, n_rows),  # HDL
            "bl_glu": np.random.normal(105, 30, n_rows),  # glucose
            "bl_hba1c": np.random.normal(5.6, 1.0, n_rows),  # HbA1c
            "bl_crp": np.random.lognormal(0.5, 1.0, n_rows),  # CRP
        }
        df = pd.DataFrame(data)

        # 添加缺失值 (约5%)
        for col in df.columns:
            if col not in ("ID", "householdid", "communityid"):
                mask = np.random.random(n_rows) < 0.05
                df.loc[mask, col] = np.nan

        logger.info(f"创建模拟 CHARLS 数据: {n_rows} 行, {len(df.columns)} 列")
        return df

    @staticmethod
    def save_sample_data(path: str | Path, n_rows: int = 200) -> Path:
        """生成并保存模拟 CHARLS 数据"""
        path = Path(path)
        df = CHARLSLoader.create_sample_data(n_rows)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logger.info(f"模拟 CHARLS 数据已保存: {path}")
        return path
