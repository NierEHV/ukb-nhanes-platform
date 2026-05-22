"""GBD 聚合数据加载与疾病负担基准比对

GBD (Global Burden of Disease) 由 IHME 发布，提供 1990-2023 年
204 个国家/地区、371 种病因的患病率、DALY、死亡等估计值。

数据通过 https://vizhub.healthdata.org/gbd-results/ 下载为 CSV-ZIP。
CSV 标准列: measure_name, location_name, sex_name, age_name,
cause_name, metric_name, year, val, upper, lower.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

logger = logging.getLogger(__name__)

# GBD CSV 标准列
_GBD_COLUMNS = [
    "measure_name", "location_name", "sex_name", "age_name",
    "cause_name", "rei_name", "metric_name", "year",
    "val", "upper", "lower",
]


class GBDLoader:
    """GBD 疾病负担数据加载器

    Usage::

        gbd = GBDLoader("data/gbd/")
        df = gbd.load("GBD_2021_Diabetes.csv")

        # 对标
        result = gbd.benchmark(
            local_prev=0.125, cause="Diabetes mellitus",
            location="China", measure="Prevalence",
        )
        # → {"local": 0.125, "global": 0.083, ...}
    """

    def __init__(self, data_dir: str = "./data/raw/gbd"):
        self.data_dir = Path(data_dir)
        self._df: Optional[pd.DataFrame] = None

    def load(self, path: str) -> pd.DataFrame:
        """加载 GBD CSV 文件。path 为绝对路径或相对 data_dir 的路径。"""
        path = Path(path)
        if not path.is_absolute():
            path = self.data_dir / path
        df = pd.read_csv(path)
        self._df = df
        logger.info(f"GBD 数据已加载: {len(df)} 行, {len(df.columns)} 列")
        return df

    @property
    def df(self) -> pd.DataFrame:
        if self._df is None:
            raise ValueError("请先调用 load() 加载数据")
        return self._df

    def query(
        self,
        cause: str = None,
        location: str = None,
        measure: str = None,
        metric: str = "Rate",
        sex: str = "Both",
        age: str = "All ages",
        year: int = None,
    ) -> pd.DataFrame:
        """按 GBD 标准维度筛选数据。所有参数可选，返回匹配行。"""
        df = self.df
        filters = {}
        for col, val in [
            ("cause_name", cause), ("location_name", location),
            ("measure_name", measure), ("metric_name", metric),
            ("sex_name", sex), ("age_name", age), ("year", year),
        ]:
            if val is not None:
                filters[col] = val
        for col, val in filters.items():
            if col not in df.columns:
                continue
            df = df[df[col] == val] if not isinstance(val, list) else df[df[col].isin(val)]
        return df

    def benchmark(
        self,
        local_val: float,
        cause: str,
        location: str = "China",
        measure: str = "Prevalence",
        metric: str = "Rate",
        year: int = 2021,
    ) -> dict:
        """将本地估计值与 GBD 全球/区域估计做比对。

        返回 Global、Region (东亚)、指定 location 三层参考值，
        以及 local/global 比值，>1 表示本地高于全球。
        """
        q = self.query(cause=cause, measure=measure, metric=metric, year=year)
        if q.empty:
            return {"error": f"未找到 GBD 数据: {cause} / {measure} / {year}"}

        def _get(loc: str) -> Optional[float]:
            row = q[q["location_name"].str.lower() == loc.lower()]
            return float(row["val"].iloc[0]) if not row.empty else None

        global_val = _get("Global")
        region_val = _get("East Asia") or _get("Southeast Asia, East Asia, and Oceania")
        location_val = _get(location)

        result = {
            "cause": cause, "measure": measure, "metric": metric, "year": year,
            "local": round(local_val, 4),
            "global": round(global_val, 4) if global_val else None,
            "region": round(region_val, 4) if region_val else None,
            "location": round(location_val, 4) if location_val else None,
            "ratio_vs_global": round(local_val / global_val, 2) if global_val else None,
        }
        logger.info(
            f"Benchmark {cause}: local={local_val}, "
            f"global={global_val}, ratio={result['ratio_vs_global']}"
        )
        return result

    def trend(
        self,
        cause: str,
        location: str = "Global",
        measure: str = "DALYs",
        metric: str = "Rate",
        years: tuple = (1990, 2021),
    ) -> pd.DataFrame:
        """获取某病因的疾病负担时间趋势。"""
        df = self.query(cause=cause, location=location, measure=measure, metric=metric)
        df = df[(df["year"] >= years[0]) & (df["year"] <= years[1])]
        return df.sort_values("year")[
            ["year", "val", "upper", "lower"]
        ].reset_index(drop=True)


class BurdenBenchmark:
    """队列疾病负担 vs GBD 基准比对

    将本地队列的患病率/死亡率等汇总指标与 GBD 参考数据做系统比对。
    """

    def __init__(self, gbd_loader: GBDLoader):
        self.gbd = gbd_loader

    def compare_prevalence(
        self,
        local_df: pd.DataFrame,
        disease_col: str,
        population_col: str = None,
        gbd_cause: str = "Diabetes mellitus",
        gbd_location: str = "China",
        gbd_year: int = 2021,
    ) -> dict:
        """对比队列患病率与 GBD 估计值。"""
        n_cases = local_df[disease_col].sum()
        n_total = len(local_df) if population_col is None else local_df[population_col].sum()
        local_prev = n_cases / n_total if n_total > 0 else 0

        benchmark = self.gbd.benchmark(
            local_val=local_prev, cause=gbd_cause,
            location=gbd_location, measure="Prevalence", year=gbd_year,
        )

        if "error" in benchmark:
            return benchmark

        benchmark["n_cases"] = int(n_cases)
        benchmark["n_total"] = int(n_total)
        benchmark["interpretation"] = (
            "高于全球水平" if benchmark.get("ratio_vs_global", 1) > 1.2
            else "低于全球水平" if benchmark.get("ratio_vs_global", 1) < 0.8
            else "与全球水平接近"
        )
        return benchmark

    # Nature 期刊 matplotlib rcParams
    _NATURE_RC = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "lines.linewidth": 1.2, "axes.spines.top": False, "axes.spines.right": False,
    }

    @staticmethod
    def trend_plot(
        trend_df: pd.DataFrame,
        local_points: list[dict] = None,
        title: str = "",
        save_path: str = None,
    ) -> plt.Figure:
        """GBD 疾病负担趋势图 — Nature 期刊标准。

        Args:
            trend_df: GBDLoader.trend() 返回值，含 year/val/upper/lower
            local_points: [{"year": 2017, "val": 520, "label": "NHANES"}, ...]
        """
        with plt.rc_context(BurdenBenchmark._NATURE_RC):
            fig, ax = plt.subplots(figsize=(8, 4.5))

            ax.fill_between(
                trend_df["year"], trend_df["lower"], trend_df["upper"],
                alpha=0.15, color="steelblue", label="95% UI",
            )
            ax.plot(
                trend_df["year"], trend_df["val"],
                color="steelblue", label="GBD Estimate",
            )

            if local_points:
                for pt in local_points:
                    ax.scatter(
                        pt["year"], pt["val"], color="darkorange",
                        s=80, zorder=5, edgecolors="white", linewidth=0.8,
                        label=pt.get("label", ""),
                    )

            ax.set_xlabel("Year")
            ax.set_ylabel(trend_df.columns[1] if len(trend_df.columns) > 1 else "")
            if title:
                ax.set_title(title, fontweight="bold")
            ax.legend(framealpha=0.8)

            if save_path:
                for fmt in [".png", ".svg"]:
                    p = save_path.replace(".png", fmt) if save_path.endswith(".png") else save_path + fmt
                    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
                logger.info(f"趋势图已保存: {save_path} (.png + .svg)")

        return fig
