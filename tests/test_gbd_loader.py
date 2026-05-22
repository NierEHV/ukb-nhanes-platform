"""GBD 数据加载与基准比对测试"""

import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from connectors.gbd.loader import GBDLoader, BurdenBenchmark


def _make_gbd_csv():
    """生成模拟GBD CSV内容"""
    return (
        "measure_name,location_name,sex_name,age_name,cause_name,"
        "rei_name,metric_name,year,val,upper,lower\n"
        "Prevalence,Global,Both,All ages,Diabetes mellitus,,Rate,2021,0.083,0.089,0.077\n"
        "Prevalence,China,Both,All ages,Diabetes mellitus,,Rate,2021,0.109,0.118,0.100\n"
        "Prevalence,Global,Both,All ages,Cardiovascular diseases,,Rate,2021,0.095,0.102,0.088\n"
        "DALYs,Global,Both,All ages,Diabetes mellitus,,Rate,2021,720,780,660\n"
        "DALYs,Global,Both,All ages,Diabetes mellitus,,Rate,2019,680,740,620\n"
        "Deaths,Global,Both,All ages,Diabetes mellitus,,Number,2021,1500000,1600000,1400000\n"
    )


@pytest.fixture
def loader():
    """提供已加载GBD数据的loader"""
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "gbd.csv"
        csv_path.write_text(_make_gbd_csv())
        gbd = GBDLoader(data_dir=tmp)
        gbd.load(str(csv_path))
        yield gbd


# ---- GBDLoader ------------------------------------------------------------

def test_load_csv(loader):
    """加载CSV后行数和列正确"""
    assert len(loader.df) == 6
    assert "cause_name" in loader.df.columns
    assert "val" in loader.df.columns


def test_query_single_filter(loader):
    """单个cause过滤"""
    result = loader.query(cause="Diabetes mellitus")
    assert len(result) > 0
    assert (result["cause_name"] == "Diabetes mellitus").all()


def test_query_multi_filter(loader):
    """cause + location + year + measure 联合过滤"""
    result = loader.query(
        cause="Diabetes mellitus", location="Global",
        measure="Prevalence", year=2021,
    )
    assert len(result) == 1
    assert result["val"].iloc[0] == 0.083


def test_query_no_match(loader):
    """不存在的cause → 空DataFrame"""
    result = loader.query(cause="NoSuchDisease")
    assert len(result) == 0


def test_benchmark_full(loader):
    """完整的基准比对"""
    result = loader.benchmark(0.15, cause="Diabetes mellitus", location="China")
    assert result["local"] == 0.15
    assert result["global"] == 0.083
    assert result["location"] == 0.109
    assert result["ratio_vs_global"] == 1.81  # 0.15/0.083 ≈ 1.81


def test_benchmark_missing():
    """病因不在数据中 → error key"""
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "gbd.csv"
        csv_path.write_text(_make_gbd_csv())
        gbd = GBDLoader(data_dir=tmp)
        gbd.load(str(csv_path))
        result = gbd.benchmark(0.1, cause="NoSuchDisease")
        assert "error" in result


# ---- BurdenBenchmark -------------------------------------------------------

@pytest.fixture
def benchmark(loader):
    return BurdenBenchmark(loader)


def test_compare_prevalence_math(benchmark):
    """验证 prevalence = n_cases / n_total"""
    df = pd.DataFrame({"diabetes": [1] * 30 + [0] * 70})
    result = benchmark.compare_prevalence(
        df, disease_col="diabetes", gbd_cause="Diabetes mellitus",
    )
    assert result["local"] == 0.3
    assert result["n_cases"] == 30
    assert result["n_total"] == 100


def test_compare_prevalence_interpretation(benchmark):
    """验证解读阈值: >1.2=高于, <0.8=低于, 中间=接近"""

    def _interpret(cases, total):
        df = pd.DataFrame({"disease": [1] * cases + [0] * (total - cases)})
        return benchmark.compare_prevalence(
            df, disease_col="disease", gbd_cause="Diabetes mellitus",
        )["interpretation"]

    # 0.083 是global rate, 所以:
    # local=0.15 → ratio≈1.81 → "高于全球水平"
    assert "高于" in _interpret(15, 100)  # ratio ≈ 1.81
    # local=0.04 → ratio≈0.48 → "低于全球水平"
    assert "低于" in _interpret(4, 100)  # ratio ≈ 0.48
    # local=0.08 → ratio≈0.96 → "接近"
    assert "接近" in _interpret(7, 90)  # ratio ≈ 0.94


def test_trend(loader):
    """时间趋势应返回多年度数据"""
    trend = loader.trend(cause="Diabetes mellitus", measure="DALYs")
    assert len(trend) == 2  # 2019, 2021
    assert list(trend.columns) == ["year", "val", "upper", "lower"]
    assert trend["year"].min() >= 1990


def test_trend_plot(loader):
    """趋势图返回Figure"""
    trend = loader.trend(cause="Diabetes mellitus", measure="DALYs")
    fig = BurdenBenchmark.trend_plot(trend, title="Test Trend")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)
