"""描述性统计分析模块测试"""

import numpy as np
import pandas as pd
from analysis.descriptive import DescriptiveAnalysis


def test_summarize_numeric():
    """测试数值变量汇总"""
    df = pd.DataFrame({
        "age": [25, 30, 35, 40, 45],
        "bmi": [20, 25, 30, 35, 40],
    })
    desc = DescriptiveAnalysis()
    result = desc.summarize(df)
    assert len(result) == 2  # 2 个变量
    assert all(result["type"] == "numeric")
    assert list(result["mean"]) == [35.0, 30.0]


def test_summarize_categorical():
    """测试分类变量汇总"""
    df = pd.DataFrame({
        "gender": ["M", "F", "M", "F", "M"],
    })
    desc = DescriptiveAnalysis()
    result = desc.summarize(df)
    assert len(result) == 1
    assert result["type"].iloc[0] == "categorical"


def test_summarize_mixed():
    """测试混合类型"""
    df = pd.DataFrame({
        "age": [25, 30, 35],
        "gender": ["M", "F", "M"],
    })
    desc = DescriptiveAnalysis()
    result = desc.summarize(df)
    assert len(result) == 2
    types = result.set_index("variable")["type"].to_dict()
    assert types["age"] == "numeric"
    assert types["gender"] == "categorical"


def test_summarize_with_missing():
    """测试含缺失值的汇总"""
    df = pd.DataFrame({
        "value": [1.0, 2.0, None, 4.0, None],
    })
    desc = DescriptiveAnalysis()
    result = desc.summarize(df)
    assert result["missing"].iloc[0] == 2
    assert result["n"].iloc[0] == 3  # 非缺失值数量


def test_summarize_by_group():
    """测试分组汇总"""
    df = pd.DataFrame({
        "group": ["A", "A", "B", "B"],
        "value": [10, 20, 30, 40],
    })
    desc = DescriptiveAnalysis()
    result = desc.summarize(df, group_col="group")
    # 2 组 * 2 个变量（value + group 本身）= 4 行
    assert len(result) == 4



def test_frequency_table():
    """测试频率表"""
    df = pd.DataFrame({
        "smoking": [0, 0, 1, 1, 1, 2],
    })
    desc = DescriptiveAnalysis()
    freq = desc.frequency_table(df, "smoking")
    assert "count" in freq.columns
    assert "percent" in freq.columns
    assert "cumulative_pct" in freq.columns
    assert freq["count"].sum() == 6


def test_cross_tabulation():
    """测试交叉列联表"""
    df = pd.DataFrame({
        "gender": ["M", "M", "F", "F"],
        "disease": [0, 1, 0, 1],
    })
    desc = DescriptiveAnalysis()
    ct = desc.cross_tabulation(df, "gender", "disease")
    assert "Total" in ct.index
    assert "Total" in ct.columns
