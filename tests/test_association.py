"""关联性分析模块测试"""

import numpy as np
import pandas as pd
from analysis.association import AssociationAnalysis


def test_correlation_matrix():
    """测试相关矩阵"""
    df = pd.DataFrame({
        "x": [1, 2, 3, 4, 5],
        "y": [2, 4, 6, 8, 10],  # 完全相关
        "z": [5, 4, 3, 2, 1],   # 完全负相关
    })
    assoc = AssociationAnalysis()
    corr = assoc.correlation_matrix(df)
    assert abs(corr.loc["x", "y"] - 1.0) < 0.001
    assert abs(corr.loc["x", "z"] - (-1.0)) < 0.001


def test_pearson_correlation():
    """测试 Pearson 相关性检验"""
    x = pd.Series([1, 2, 3, 4, 5])
    y = pd.Series([2, 4, 6, 8, 10])
    assoc = AssociationAnalysis()
    result = assoc.correlation_test(x, y, method="pearson")
    assert abs(result["correlation"] - 1.0) < 0.001
    assert result["significant"] == True


def test_spearman_correlation():
    """测试 Spearman 相关性检验"""
    x = pd.Series([1, 2, 3, 4, 5])
    y = pd.Series([5, 4, 3, 2, 1])
    assoc = AssociationAnalysis()
    result = assoc.correlation_test(x, y, method="spearman")
    assert abs(result["correlation"] - (-1.0)) < 0.001


def test_logistic_regression():
    """测试逻辑回归"""
    np.random.seed(42)
    n = 200
    df = pd.DataFrame({
        "outcome": np.random.choice([0, 1], n, p=[0.5, 0.5]),
        "age": np.random.normal(50, 10, n),
        "bmi": np.random.normal(27, 5, n),
    })
    assoc = AssociationAnalysis()
    result = assoc.logistic_regression(df, "outcome", ["age", "bmi"])
    assert "or" in result.columns  # 优势比
    assert "p_value" in result.columns
    assert "ci_lower" in result.columns
    assert "ci_upper" in result.columns
    assert len(result) == 3  # const + age + bmi


def test_linear_regression():
    """测试线性回归"""
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({
        "height": np.random.normal(170, 10, n),
        "weight": np.random.normal(70, 15, n),
        "age": np.random.normal(40, 15, n),
    })
    assoc = AssociationAnalysis()
    result = assoc.linear_regression(df, "height", ["weight", "age"])
    assert "coef" in result.columns
    assert "p_value" in result.columns
    assert len(result) == 3  # const + weight + age


def test_ttest():
    """测试 t 检验"""
    df = pd.DataFrame({
        "group": ["A", "A", "A", "B", "B", "B"],
        "value": [1, 2, 3, 4, 5, 6],
    })
    assoc = AssociationAnalysis()
    result = assoc.t_test(df, "value", "group")
    assert result["test"] == "independent_t_test"
    assert result["p_value"] is not None
    assert "mean1" in result
    assert "mean2" in result


def test_chi_square():
    """测试卡方检验"""
    df = pd.DataFrame({
        "smoking": [0, 0, 0, 1, 1, 1],
        "disease": [0, 0, 1, 1, 1, 1],
    })
    assoc = AssociationAnalysis()
    result = assoc.chi_square(df, "smoking", "disease")
    assert result["test"] == "chi_square"
    assert "p_value" in result


def test_anova():
    """测试方差分析"""
    df = pd.DataFrame({
        "group": ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
        "value": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    })
    assoc = AssociationAnalysis()
    result = assoc.anova(df, "value", "group")
    assert result["test"] == "one_way_anova"
    assert "f_statistic" in result
