"""关联性分析模块 - 回归分析、相关性检验"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

logger = logging.getLogger(__name__)


class AssociationAnalysis:
    """关联性分析器"""

    @staticmethod
    def correlation_matrix(
        df: pd.DataFrame, method: str = "pearson"
    ) -> pd.DataFrame:
        """计算相关矩阵"""
        numeric_df = df.select_dtypes(include=[np.number])
        return numeric_df.corr(method=method)

    @staticmethod
    def correlation_test(x: pd.Series, y: pd.Series, method: str = "pearson") -> dict:
        """相关性检验"""
        clean = pd.concat([x, y], axis=1).dropna()
        if len(clean) < 3:
            return {"error": "样本量不足"}

        x_clean, y_clean = clean.iloc[:, 0], clean.iloc[:, 1]

        if method == "pearson":
            corr, pval = stats.pearsonr(x_clean, y_clean)
        elif method == "spearman":
            corr, pval = stats.spearmanr(x_clean, y_clean)
        else:
            raise ValueError(f"不支持的方法: {method}")

        return {
            "method": method,
            "correlation": round(corr, 4),
            "p_value": round(pval, 4),
            "n": len(clean),
            "significant": pval < 0.05,
        }

    @staticmethod
    def logistic_regression(
        df: pd.DataFrame, outcome: str, predictors: list[str]
    ) -> pd.DataFrame:
        """逻辑回归分析"""
        clean_df = df[[outcome] + predictors].dropna()
        if len(clean_df) < 10:
            raise ValueError("样本量不足")

        X = clean_df[predictors]
        X = sm.add_constant(X)
        y = clean_df[outcome]

        model = sm.Logit(y, X).fit(disp=False)
        summary = model.summary2().tables[1]

        result = pd.DataFrame({
            "variable": summary.index,
            "coef": summary["Coef."].values,
            "or": np.exp(summary["Coef."].values),
            "se": summary["Std.Err."].values,
            "z": summary["z"].values,
            "p_value": summary["P>|z|"].values,
            "ci_lower": np.exp(summary["Coef."].values - 1.96 * summary["Std.Err."].values),
            "ci_upper": np.exp(summary["Coef."].values + 1.96 * summary["Std.Err."].values),
        })

        logger.info(f"逻辑回归: {outcome} ~ {' + '.join(predictors)}")
        logger.info(f"  n={len(clean_df)}, 伪R²={round(model.prsquared, 4)}")
        return result

    @staticmethod
    def linear_regression(
        df: pd.DataFrame, outcome: str, predictors: list[str]
    ) -> pd.DataFrame:
        """线性回归分析"""
        clean_df = df[[outcome] + predictors].dropna()
        if len(clean_df) < 10:
            raise ValueError("样本量不足")

        X = clean_df[predictors]
        X = sm.add_constant(X)
        y = clean_df[outcome]

        model = sm.OLS(y, X).fit()
        summary = model.summary2().tables[1]

        result = pd.DataFrame({
            "variable": summary.index,
            "coef": summary["Coef."].values,
            "se": summary["Std.Err."].values,
            "t": summary["t"].values,
            "p_value": summary["P>|t|"].values,
            "ci_lower": summary["[0.025"].values,
            "ci_upper": summary["0.975]"].values,
        })

        logger.info(f"线性回归: {outcome} ~ {' + '.join(predictors)}")
        logger.info(f"  n={len(clean_df)}, R²={round(model.rsquared, 4)}")
        return result

    @staticmethod
    def t_test(df: pd.DataFrame, value_col: str, group_col: str) -> dict:
        """独立样本 t 检验"""
        groups = df[group_col].dropna().unique()
        if len(groups) != 2:
            raise ValueError("t 检验需要恰好两个组")

        group1 = df[df[group_col] == groups[0]][value_col].dropna()
        group2 = df[df[group_col] == groups[1]][value_col].dropna()

        stat, pval = stats.ttest_ind(group1, group2)

        return {
            "test": "independent_t_test",
            "group1": str(groups[0]),
            "group2": str(groups[1]),
            "mean1": round(group1.mean(), 2),
            "mean2": round(group2.mean(), 2),
            "t_statistic": round(stat, 4),
            "p_value": round(pval, 4),
            "significant": pval < 0.05,
        }

    @staticmethod
    def chi_square(df: pd.DataFrame, col1: str, col2: str) -> dict:
        """卡方检验"""
        contingency = pd.crosstab(df[col1], df[col2])
        if contingency.shape[0] < 2 or contingency.shape[1] < 2:
            return {
                "test": "chi_square",
                "variable1": col1,
                "variable2": col2,
                "error": "列联表维度不足，无法计算卡方检验",
            }
        try:
            chi2, pval, dof, expected = stats.chi2_contingency(contingency)
        except ValueError as e:
            return {
                "test": "chi_square",
                "variable1": col1,
                "variable2": col2,
                "error": str(e),
            }

        return {
            "test": "chi_square",
            "variable1": col1,
            "variable2": col2,
            "chi2": round(chi2, 4),
            "dof": dof,
            "p_value": round(pval, 4),
            "significant": pval < 0.05,
        }

    @staticmethod
    def anova(df: pd.DataFrame, value_col: str, group_col: str) -> dict:
        """单因素方差分析"""
        groups = [g.dropna() for _, g in df.groupby(group_col)[value_col]]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) < 2:
            return {
                "test": "one_way_anova",
                "value": value_col,
                "group": group_col,
                "error": f"需要至少2个有效组，当前只有 {len(groups)} 个",
            }
        f_stat, pval = stats.f_oneway(*groups)

        return {
            "test": "one_way_anova",
            "value": value_col,
            "group": group_col,
            "f_statistic": round(f_stat, 4),
            "p_value": round(pval, 4),
            "significant": pval < 0.05,
        }
