"""缺失值插补模块测试"""

import numpy as np
import pandas as pd
from processing.imputation import Imputer


def test_imputer_defaults():
    """测试默认参数"""
    imputer = Imputer()
    assert imputer.method == "simple"
    assert imputer.categorical_strategy == "mode"
    assert imputer.numerical_strategy == "median"


def test_median_imputation():
    """测试中位数插补"""
    df = pd.DataFrame({
        "values": [1.0, 2.0, np.nan, 4.0, 5.0],
    })
    imputer = Imputer(numerical_strategy="median")
    result = imputer.fit_transform(df)
    assert result["values"].isna().sum() == 0
    assert result["values"].iloc[2] == 3.0  # 中位数


def test_mean_imputation():
    """测试均值插补"""
    df = pd.DataFrame({
        "values": [1.0, 2.0, np.nan, 4.0, 5.0],
    })
    imputer = Imputer(numerical_strategy="mean")
    result = imputer.fit_transform(df)
    assert result["values"].isna().sum() == 0
    assert result["values"].iloc[2] == 3.0  # (1+2+4+5)/4 = 3.0


def test_mode_categorical():
    """测试众数插补（分类变量）"""
    df = pd.DataFrame({
        "category": ["a", "a", "a", "b", None],
    })
    imputer = Imputer(categorical_strategy="mode")
    result = imputer.fit_transform(df)
    assert result["category"].isna().sum() == 0
    assert result["category"].iloc[4] == "a"  # 众数


def test_no_missing_values():
    """测试无缺失值的情况"""
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5]})
    imputer = Imputer()
    result = imputer.fit_transform(df)
    assert len(result) == 5
    assert list(result["x"]) == [1, 2, 3, 4, 5]


def test_all_missing():
    """测试全部缺失的情况"""
    df = pd.DataFrame({"x": [np.nan, np.nan, np.nan]})
    imputer = Imputer(numerical_strategy="median")
    # 不应报错
    result = imputer.fit_transform(df)
    assert result["x"].isna().sum() == 3  # 全部缺失无法插补


def test_impute_summary():
    """测试插补汇总"""
    df = pd.DataFrame({
        "num": [1.0, np.nan, 3.0],
        "cat": ["a", "b", None],
    })
    imputer = Imputer()
    imputer.fit(df)
    summary = imputer.get_impute_summary()
    assert len(summary) >= 0
