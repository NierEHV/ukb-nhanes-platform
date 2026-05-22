"""生存分析模块 - Kaplan-Meier 和 Cox 比例风险模型

通过 R bridge 调用 R 的 survival 包进行计算。
也提供纯 Python 的基础实现用于快速探索。
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# R 变量名安全模式：字母开头，仅包含字母、数字、下划线和点号
_R_SAFE_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_.]*$")


def _assert_safe_r_name(name: str) -> None:
    """验证标识符是否可以作为 R 变量名，防止代码注入"""
    if not _R_SAFE_NAME_RE.match(name):
        raise ValueError(
            f"非法的 R 标识符: '{name}'。"
            "列名只能包含字母、数字、下划线和点号，且必须以字母开头。"
        )


class SurvivalAnalysis:
    """生存分析器

    提供 Kaplan-Meier 估计和 Cox 比例风险模型。
    默认使用 Python 基础实现，可通过 use_r=True 启用 R 后端。
    """

    def __init__(self, use_r: bool = False):
        self.use_r = use_r

    def kaplan_meier(
        self, df: pd.DataFrame, time_col: str, event_col: str, group_col: str = None
    ) -> pd.DataFrame:
        """Kaplan-Meier 生存曲线估计

        Args:
            df: 输入数据
            time_col: 生存时间列
            event_col: 事件列 (1=发生, 0=删失)
            group_col: 分组列

        Returns:
            含时间、生存概率、标准误的 DataFrame
        """
        if self.use_r:
            return self._km_r(df, time_col, event_col, group_col)

        return self._km_python(df, time_col, event_col, group_col)

    def _km_python(
        self, df: pd.DataFrame, time_col: str, event_col: str, group_col: str = None
    ) -> pd.DataFrame:
        """Python 版 Kaplan-Meier 估计"""
        clean = df[[time_col, event_col] + ([group_col] if group_col else [])].dropna()
        if group_col:
            groups = clean[group_col].unique()
            results = []
            for group in groups:
                group_df = clean[clean[group_col] == group]
                km = self._compute_km(group_df[time_col], group_df[event_col])
                km[group_col] = str(group)
                results.append(km)
            return pd.concat(results, ignore_index=True)
        else:
            return self._compute_km(clean[time_col], clean[event_col])

    @staticmethod
    def _compute_km(times: pd.Series, events: pd.Series) -> pd.DataFrame:
        """计算 Kaplan-Meier 估计

        对所有观测按时间排序后，在每个唯一事件时间点计算：
        - 生存概率: S(t) = S(prev) * (1 - d_j / n_j)
        - 标准误 (Greenwood): SE(S(t)) = S(t) * sqrt(sum(d_j / (n_j * (n_j - d_j))))
          其中 d_j = 时点 j 的事件数, n_j = 时点 j 的风险集大小
        """
        data = pd.DataFrame({"time": times, "event": events})
        data = data.sort_values("time")

        event_times = data[data["event"] == 1]["time"].unique()
        event_times.sort()

        records = []
        n_total = len(data)
        surv = 1.0
        greenwood_sum = 0.0

        records.append({
            "time": 0, "n_risk": n_total, "n_event": 0,
            "survival": 1.0, "se": 0.0,
        })

        for t in event_times:
            # n_j: 当前时间点及之后还在风险集中的观测数
            n_risk = len(data[data["time"] >= t])
            at_t = data[data["time"] == t]
            n_events = int((at_t["event"] == 1).sum())
            n_censored = int((at_t["event"] == 0).sum())

            if n_risk > 0 and n_events > 0:
                surv *= (1 - n_events / n_risk)
                if n_risk > n_events:
                    greenwood_sum += n_events / (n_risk * (n_risk - n_events))

            se = surv * np.sqrt(greenwood_sum) if greenwood_sum > 0 else 0.0

            records.append({
                "time": t,
                "n_risk": n_risk,
                "n_event": n_events,
                "n_censored": n_censored,
                "survival": round(surv, 4),
                "se": round(se, 4),
            })

        return pd.DataFrame(records)

    @staticmethod
    def median_survival_time(km_df: pd.DataFrame) -> float:
        """从 KM 估计中提取中位生存时间"""
        below_half = km_df[km_df["survival"] <= 0.5]
        if below_half.empty:
            return np.inf
        return below_half["time"].iloc[0]

    def _km_r(self, df, time_col, event_col, group_col=None):
        """通过 R 计算 KM（需要 rpy2）"""
        _assert_safe_r_name(time_col)
        _assert_safe_r_name(event_col)
        if group_col is not None:
            _assert_safe_r_name(group_col)

        try:
            from r_bridge.runner import RBridge
            r = RBridge()
            # 将数据传递给 R
            r.assign("surv_data", df[[time_col, event_col] + ([group_col] if group_col else [])])
            # R 代码
            r_script = f"""
            library(survival)
            surv_obj <- Surv({time_col}, {event_col})
            """
            if group_col:
                r_script += f"""
                fit <- survfit(surv_obj ~ {group_col}, data=surv_data)
                """
            else:
                r_script += """
                fit <- survfit(surv_obj ~ 1, data=surv_data)
                """
            r_script += """
            summary_df <- data.frame(
                time = fit$time,
                n_risk = fit$n.risk,
                n_event = fit$n.event,
                survival = fit$surv,
                se = fit$std.err
            )
            """
            r.run(r_script)
            return r.get("summary_df")
        except ImportError:
            logger.warning("rpy2 未安装，回退到 Python 实现")
            return self._km_python(df, time_col, event_col, group_col)

    def cox_ph(
        self, df: pd.DataFrame, time_col: str, event_col: str, predictors: list[str]
    ) -> pd.DataFrame:
        """Cox 比例风险模型

        优先使用 R survival 包，不可用时回退到 Python lifelines/statsmodels。

        Args:
            df: 输入数据
            time_col: 生存时间列
            event_col: 事件列
            predictors: 预测变量列表

        Returns:
            含 HR、CI、p 值的 DataFrame
        """
        # 尝试 R 后端
        try:
            return self._cox_r(df, time_col, event_col, predictors)
        except (ImportError, Exception) as e:
            logger.debug("R Cox 不可用 (%s)，回退 Python 实现", e)

        # Python 回退：优先 scikit-survival
        try:
            return self._cox_skurv(df, time_col, event_col, predictors)
        except ImportError:
            logger.debug("scikit-survival 未安装，尝试 lifelines")

        # lifelines 回退 (已停止维护)
        try:
            return self._cox_lifelines(df, time_col, event_col, predictors)
        except ImportError:
            logger.debug("lifelines 未安装，尝试 statsmodels")

        # statsmodels 回退
        try:
            return self._cox_statsmodels(df, time_col, event_col, predictors)
        except ImportError:
            raise ImportError(
                "Cox 回归需要安装以下任一："
                "pip install scikit-survival   (推荐)  或  pip install lifelines  或  pip install statsmodels"
            )

    def _cox_r(self, df, time_col, event_col, predictors):
        """通过 rpy2 调用 R survival 包"""
        _assert_safe_r_name(time_col)
        _assert_safe_r_name(event_col)
        for p in predictors:
            _assert_safe_r_name(p)

        from r_bridge.runner import RBridge
        r = RBridge()
        cols = [time_col, event_col] + predictors
        r.assign("cox_data", df[cols].dropna())

        pred_formula = " + ".join(predictors)
        r.run(f"""
        library(survival)
        cox_model <- coxph(Surv({time_col}, {event_col}) ~ {pred_formula}, data=cox_data)
        summary_cox <- summary(cox_model)
        hr <- exp(coef(cox_model))
        ci <- exp(confint(cox_model))
        result_df <- data.frame(
            variable = names(hr),
            hr = round(hr, 4),
            ci_lower = round(ci[,1], 4),
            ci_upper = round(ci[,2], 4),
            p_value = round(summary_cox$coefficients[, "Pr(>|z|)"], 4),
            n = nrow(cox_data)
        )
        """)
        result = r.get("result_df")
        logger.info(f"Cox PH (R): {len(predictors)} 个变量, n={len(df[cols].dropna())}")
        return result

    @staticmethod
    def _cox_skurv(df, time_col, event_col, predictors):
        """Python scikit-survival 版 Cox PH"""
        from sksurv.linear_model import CoxPHSurvivalAnalysis

        clean = df[[time_col, event_col] + predictors].dropna()

        y = np.empty(len(clean), dtype=[("event", bool), ("time", float)])
        y["event"] = clean[event_col].values.astype(bool)
        y["time"] = clean[time_col].values.astype(float)

        estimator = CoxPHSurvivalAnalysis()
        estimator.fit(clean[predictors].values, y)

        coef = estimator.coef_
        # scikit-survival 不直接提供 SE，用数值方法估计
        se = np.full_like(coef, np.nan)
        try:
            from sksurv.metrics import concordance_index_censored
            # 使用协方差矩阵（如果可用）
            if hasattr(estimator, "_var"):
                se = np.sqrt(np.diag(estimator._var))
        except Exception:
            pass

        hr = np.exp(coef)
        ci_lower = np.exp(coef - 1.96 * se) if not np.all(np.isnan(se)) else np.full_like(hr, np.nan)
        ci_upper = np.exp(coef + 1.96 * se) if not np.all(np.isnan(se)) else np.full_like(hr, np.nan)

        return pd.DataFrame({
            "variable": predictors,
            "hr": np.round(hr, 4),
            "ci_lower": np.round(ci_lower, 4),
            "ci_upper": np.round(ci_upper, 4),
            "p_value": np.nan,
            "n": len(clean),
        })

    @staticmethod
    def _cox_lifelines(df, time_col, event_col, predictors):
        """Python lifelines 版 Cox PH"""
        from lifelines import CoxPHFitter

        clean = df[[time_col, event_col] + predictors].dropna()
        cph = CoxPHFitter()
        cph.fit(clean, duration_col=time_col, event_col=event_col)
        summary = cph.summary

        return pd.DataFrame({
            "variable": summary.index,
            "hr": round(np.exp(summary["coef"]), 4),
            "ci_lower": round(np.exp(summary["coef"] - 1.96 * summary["se(coef)"]), 4),
            "ci_upper": round(np.exp(summary["coef"] + 1.96 * summary["se(coef)"]), 4),
            "p_value": round(summary["p"], 4),
            "n": len(clean),
        }).reset_index(drop=True)

    @staticmethod
    def _cox_statsmodels(df, time_col, event_col, predictors):
        """Python statsmodels 版 Cox PH"""
        import statsmodels.api as sm

        clean = df[[time_col, event_col] + predictors].dropna()
        X = sm.add_constant(clean[predictors])
        model = sm.PHReg(clean[[event_col, time_col]], X, status=clean[event_col])
        result = model.fit()

        return pd.DataFrame({
            "variable": ["const"] + predictors,
            "hr": round(np.exp(result.params), 4),
            "ci_lower": round(np.exp(result.conf_int().iloc[:, 0]), 4),
            "ci_upper": round(np.exp(result.conf_int().iloc[:, 1]), 4),
            "p_value": round(result.pvalues, 4),
            "n": len(clean),
        }).reset_index(drop=True)
