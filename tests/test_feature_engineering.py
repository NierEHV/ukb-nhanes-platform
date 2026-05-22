"""特征工程模块测试"""

import numpy as np
import pandas as pd
from processing.feature_engineering import FeatureEngineer


def test_derived_bmi_category():
    """测试 BMI 分类衍生变量"""
    df = pd.DataFrame({"bmi": [17.0, 22.0, 27.0, 32.0]})
    fe = FeatureEngineer()
    result = fe.create_derived_features(df)
    assert "bmi_category" in result.columns
    categories = result["bmi_category"].tolist()
    assert "underweight" in str(categories)
    assert "normal" in str(categories)
    assert "overweight" in str(categories)
    assert "obese" in str(categories)


def test_derived_age_group():
    """测试年龄分组衍生变量"""
    df = pd.DataFrame({"age": [10, 25, 35, 50, 65, 80]})
    fe = FeatureEngineer()
    result = fe.create_derived_features(df)
    assert "age_group" in result.columns


def test_derived_waist_to_height():
    """测试腰围身高比"""
    df = pd.DataFrame({
        "waist_circumference": [80, 90],
        "height": [160, 175],
    })
    fe = FeatureEngineer()
    result = fe.create_derived_features(df)
    assert "waist_to_height" in result.columns
    expected = [80/160, 90/175]
    assert abs(result["waist_to_height"].iloc[0] - expected[0]) < 0.01


def test_standard_scaling():
    """测试标准化"""
    df = pd.DataFrame({
        "age": [30, 40, 50, 60, 70],
        "bmi": [20, 25, 30, 35, 40],
    })
    fe = FeatureEngineer(scaling="standard")
    result = fe.scale_features(df, columns=["age", "bmi"])
    # 标准化后均值应接近 0，标准差接近 1
    assert abs(result["age"].mean()) < 1e-8
    assert abs(result["age"].std(ddof=0) - 1.0) < 1e-8


def test_minmax_scaling():
    """测试 MinMax 归一化"""
    df = pd.DataFrame({"value": [10, 20, 30, 40, 50]})
    fe = FeatureEngineer(scaling="minmax")
    result = fe.scale_features(df)
    assert result["value"].min() == 0.0
    assert result["value"].max() == 1.0


def test_robust_scaling():
    """测试 Robust 缩放"""
    df = pd.DataFrame({"value": [1, 2, 3, 4, 5, 100]})
    fe = FeatureEngineer(scaling="robust")
    result = fe.scale_features(df)
    assert result["value"].isna().sum() == 0


def test_no_scaling():
    """测试跳过缩放"""
    df = pd.DataFrame({"x": [1, 2, 3]})
    fe = FeatureEngineer(scaling="none")
    result = fe.scale_features(df)
    assert list(result["x"]) == [1, 2, 3]


def test_onehot_encoding():
    """测试独热编码"""
    df = pd.DataFrame({
        "color": ["red", "blue", "green", "blue"],
        "size": ["s", "m", "l", "m"],
    })
    fe = FeatureEngineer()
    result = fe.encode_categorical(df, method="onehot")
    # 独热会添加更多列
    assert len(result.columns) > len(df.columns)


def test_label_encoding():
    """测试标签编码"""
    df = pd.DataFrame({"color": ["red", "blue", "green"]})
    fe = FeatureEngineer()
    result = fe.encode_categorical(df, method="label")
    assert "color" in result.columns
    # 应被编码为 0, 1, 2
    assert result["color"].dtype in (int, "int8", "int32", "int64")


def test_get_scaler():
    """测试获取 scaler"""
    df = pd.DataFrame({"x": [1, 2, 3]})
    fe = FeatureEngineer(scaling="standard")
    fe.scale_features(df)
    scaler = fe.get_scaler()
    assert scaler is not None
