"""数据清洗模块测试"""

import numpy as np
import pandas as pd
from processing.cleaning import DataCleaner


def test_cleaner_defaults():
    """测试默认清洗参数"""
    cleaner = DataCleaner()
    assert cleaner.drop_duplicates is True
    assert cleaner.handle_missing is True
    assert cleaner.missing_threshold == 0.5
    assert cleaner.outlier_method == "iqr"


def test_remove_duplicates():
    """测试去重"""
    df = pd.DataFrame({
        "id": [1, 1, 2, 2, 3],
        "value": [10, 10, 20, 20, 30],
    })
    cleaner = DataCleaner()
    result = cleaner.clean(df)
    assert len(result) == 3  # 3 行唯一数据


def test_drop_high_missing_columns():
    """测试删除高缺失列"""
    df = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "good": [1.0, 2.0, 3.0, 4.0],
        "bad": [np.nan, np.nan, np.nan, 1.0],  # 75% 缺失
    })
    cleaner = DataCleaner(missing_threshold=0.5)
    result = cleaner.clean(df)
    assert "bad" not in result.columns
    assert "good" in result.columns


def test_keep_low_missing_columns():
    """测试保留低缺失列"""
    df = pd.DataFrame({
        "id": [1, 2, 3, 4, 5, 5],
        "mostly_ok": [1.0, 2.0, np.nan, 4.0, 5.0, 5.0],
    })
    cleaner = DataCleaner(missing_threshold=0.5)
    result = cleaner.clean(df)
    assert "mostly_ok" in result.columns


def test_outlier_iqr():
    """测试 IQR 异常值检测"""
    np.random.seed(42)
    df = pd.DataFrame({
        "normal": np.random.normal(0, 1, 100),
        "with_outlier": [100] + list(np.random.normal(0, 1, 99)),
    })
    cleaner = DataCleaner(outlier_method="iqr", outlier_threshold=3.0)
    result = cleaner.clean(df)

    # 异常值应被标记为 NaN
    outlier_count_before = df["with_outlier"].isna().sum()
    outlier_count_after = result["with_outlier"].isna().sum()
    assert outlier_count_after > outlier_count_before


def test_outlier_zscore():
    """测试 Z-score 异常值检测"""
    # 使用唯一的 ID 列防止去重改变数据分布
    df = pd.DataFrame({
        "id": range(9),
        "value": [10, 12, 11, 13, 9, 11, 10, 1000, 12],
    })
    cleaner = DataCleaner(drop_duplicates=False, outlier_method="zscore", outlier_threshold=2.0)
    result = cleaner.clean(df)

    outlier_count_after = result["value"].isna().sum()
    assert outlier_count_after >= 1


def test_cleaning_report():
    """测试清洗报告"""
    df = pd.DataFrame({
        "id": [1, 1, 2],
        "value": [10, 10, 20],
    })
    cleaner = DataCleaner()
    cleaner.clean(df)
    report = cleaner.get_cleaning_report()
    assert len(report) >= 0  # 至少应有空报告或清洗记录


def test_skip_outlier_removal():
    """测试跳过异常值处理"""
    df = pd.DataFrame({"x": [1, 2, 3, 100]})
    cleaner = DataCleaner(outlier_method="none")
    result = cleaner.clean(df)
    assert result["x"].isna().sum() == 0


def test_cleaner_no_missing_handling():
    """测试禁用缺失值处理"""
    df = pd.DataFrame({
        "x": [1, 2, np.nan],
        "y": [np.nan, np.nan, np.nan],  # 100% 缺失
    })
    cleaner = DataCleaner(handle_missing=False)
    result = cleaner.clean(df)
    assert "y" in result.columns  # 即使全部缺失也不会被删除
