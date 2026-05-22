"""GBD (Global Burden of Disease) 连接器

GBD 数据来自 IHME (Institute for Health Metrics and Evaluation)。
数据格式为聚合估计值，非个体级数据。
CSV 下载地址: https://vizhub.healthdata.org/gbd-results/
"""
from connectors.gbd.loader import GBDLoader, BurdenBenchmark

__all__ = ["GBDLoader", "BurdenBenchmark"]
