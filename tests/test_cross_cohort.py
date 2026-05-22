"""跨数据库联合分析测试"""

import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from analysis.cross_cohort import CrossCohortAnalysis


def _make_synthetic_datasets(n=150):
    """生成3个合成数据集用于测试。同质性：age效应量一致。"""
    np.random.seed(42)
    datasets = {}
    for db_name, base_p, age_or in [
        ("NHANES", 0.15, 1.02),
        ("UKB", 0.12, 1.02),
        ("CHARLS", 0.18, 1.02),
    ]:
        age = np.random.normal(55, 12, n)
        bmi = np.random.normal(27, 5, n)
        smoking = np.random.choice(["never", "former", "current"], n)
        logit = np.log(base_p / (1 - base_p)) + np.log(age_or) * (age - 55) / 10
        diabetes = np.random.binomial(1, 1 / (1 + np.exp(-logit)))
        datasets[db_name] = pd.DataFrame({
            "age": age, "bmi": bmi,
            "smoking_status": smoking, "diabetes": diabetes,
        })
    return datasets


# ---- table_one ------------------------------------------------------------

def test_table_one_numeric():
    """连续变量table_one应显示 mean ± SD"""
    cca = CrossCohortAnalysis(_make_synthetic_datasets())
    t1 = cca.table_one(["age", "bmi"])
    assert len(t1) == 2
    assert list(t1.columns[:2]) == ["variable", "NHANES"]
    assert "±" in t1.loc[0, "NHANES"]  # mean ± sd format


def test_table_one_categorical():
    """分类变量table_one应显示 top_category (xx%)"""
    cca = CrossCohortAnalysis(_make_synthetic_datasets())
    t1 = cca.table_one(["smoking_status"])
    assert len(t1) == 1
    assert "%" in str(t1.loc[0, "NHANES"])


# ---- meta_logistic --------------------------------------------------------

def test_meta_logistic_basic():
    """3库meta logistic：应有9行per-db + pooled行"""
    cca = CrossCohortAnalysis(_make_synthetic_datasets())
    meta = cca.meta_logistic("diabetes", ["age", "bmi"])
    # 3 dbs x 3 vars (const + 2 pred) = 9 per-db + pooled rows per var
    assert len(meta) >= 9
    dbs = set(meta["db"].unique())
    assert "NHANES" in dbs and "UKB" in dbs and "CHARLS" in dbs
    assert "pooled_fixed" in dbs
    assert "pooled_random" in dbs


def test_meta_logistic_columns():
    """输出列完整性"""
    cca = CrossCohortAnalysis(_make_synthetic_datasets())
    meta = cca.meta_logistic("diabetes", ["age", "bmi"])
    for col in ["variable", "db", "or", "ci_lower", "ci_upper", "se", "p_value", "n_studies"]:
        assert col in meta.columns, f"缺少列: {col}"


def test_meta_logistic_single_db():
    """单库不崩溃：应该有per-db行，无pooled行（n_studies < 2）"""
    ds = _make_synthetic_datasets()
    cca = CrossCohortAnalysis({"NHANES": ds["NHANES"]})
    meta = cca.meta_logistic("diabetes", ["age", "bmi"])
    assert len(meta) > 0
    # 单库时pooled行不会生成（n_studies < 2）
    pooled = meta[meta["db"].str.startswith("pooled")]
    assert len(pooled) == 0


def test_meta_logistic_one_db_fails():
    """一个库缺少outcome列 → 跳过，其余继续"""
    datasets = _make_synthetic_datasets()
    bad_df = datasets["NHANES"].drop(columns=["diabetes"])
    cca = CrossCohortAnalysis({"NHANES": bad_df, "UKB": datasets["UKB"]})
    meta = cca.meta_logistic("diabetes", ["age", "bmi"])
    dbs = set(meta["db"].unique())
    assert "NHANES" not in dbs
    assert "UKB" in dbs


# ---- _pool_estimates ------------------------------------------------------

def test_pool_estimates_homogeneous():
    """同质性数据：I² 应接近0"""
    cca = CrossCohortAnalysis(_make_synthetic_datasets())
    meta = cca.meta_logistic("diabetes", ["age"])
    pooled = meta[meta["variable"] == "age"]
    fixed = pooled[pooled["db"] == "pooled_fixed"]
    assert len(fixed) > 0
    i2_val = fixed["I2"].values[0]
    assert i2_val < 50, f"同质性假设下I²应较低，实际: {i2_val}"


def test_pool_estimates_heterogeneous():
    """异质性数据：手动构造效应量发散的3库数据"""
    np.random.seed(99)
    datasets = {}
    for db, true_or in [("A", 1.5), ("B", 0.8), ("C", 2.5)]:
        x = np.random.normal(0, 1, 300)
        z = np.log(true_or) * x + np.random.normal(0, 0.1, 300)
        y = (1 / (1 + np.exp(-z))) > 0.5
        datasets[db] = pd.DataFrame({"x": x, "y": y.astype(int)})

    cca = CrossCohortAnalysis(datasets)
    meta = cca.meta_logistic("y", ["x"])
    pooled = meta[meta["db"] == "pooled_fixed"]
    i2_vals = pooled["I2"].values
    assert any(v > 50 for v in i2_vals), f"异质性数据应有高I², 实际: {i2_vals}"


# ---- forest_plot ----------------------------------------------------------

def test_forest_plot_basic():
    """返回matplotlib Figure"""
    cca = CrossCohortAnalysis(_make_synthetic_datasets())
    meta = cca.meta_logistic("diabetes", ["age", "bmi"])
    fig = CrossCohortAnalysis.forest_plot(meta, title="Test Forest")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_forest_plot_save():
    """验证保存到文件"""
    cca = CrossCohortAnalysis(_make_synthetic_datasets())
    meta = cca.meta_logistic("diabetes", ["age", "bmi"])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "forest.png"
        fig = CrossCohortAnalysis.forest_plot(meta, save_path=str(path))
        plt.close(fig)
        assert path.exists()


def test_forest_plot_empty_raises():
    """空数据→ ValueError"""
    with pytest.raises(ValueError):
        CrossCohortAnalysis.forest_plot(pd.DataFrame({"a": []}))
