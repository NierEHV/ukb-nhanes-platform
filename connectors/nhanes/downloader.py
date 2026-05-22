"""NHANES 数据下载器 - 从 CDC 官网自动获取数据

NHANES 数据以 SAS .XPT 格式发布，按周期 (cycle) 和组件 (component) 组织。
CDC 数据地址格式:
  https://wwwn.cdc.gov/Nchs/Nhanes/{cycle}/{component}.xpt

参考开源项目: nhanesA (R), nhanesdata (R)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin

import pandas as pd
import requests

logger = logging.getLogger(__name__)


# NHANES 周期与对应组件前缀映射
CYCLE_COMPONENTS = {
    "2017-2018": {
        "DEMO": "DEMO_J",  # 人口学
        "DIQ": "DIQ_J",    # 糖尿病
        "BPQ": "BPQ_J",    # 血压
        "BMX": "BMX_J",    # 身体测量
        "MCQ": "MCQ_J",    # 医疗条件
        "SMQ": "SMQ_J",    # 吸烟
        "ALQ": "ALQ_J",    # 饮酒
        "LAB": "LAB_J",    # 实验室
    },
    "2015-2016": {
        "DEMO": "DEMO_I",
        "DIQ": "DIQ_I",
        "BPQ": "BPQ_I",
        "BMX": "BMX_I",
        "MCQ": "MCQ_I",
        "SMQ": "SMQ_I",
        "ALQ": "ALQ_I",
    },
    "2013-2014": {
        "DEMO": "DEMO_H",
        "DIQ": "DIQ_H",
        "BPQ": "BPQ_H",
        "BMX": "BMX_H",
        "MCQ": "MCQ_H",
        "SMQ": "SMQ_H",
        "ALQ": "ALQ_H",
    },
}


class NHANESDownloader:
    """NHANES 数据下载器"""

    def __init__(
        self,
        base_url: str = "https://wwwn.cdc.gov/Nchs",
        data_dir: str | Path = "./data/raw/nhanes",
        cache_dir: str | Path = "./data/cache/nhanes",
        timeout: int = 60,
    ):
        self.base_url = base_url.rstrip("/")
        self.data_dir = Path(data_dir)
        self.cache_dir = Path(cache_dir)
        self.timeout = timeout
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_available_cycles(self) -> list[str]:
        """返回支持的 NHANES 周期列表"""
        return list(CYCLE_COMPONENTS.keys())

    def get_available_components(self, cycle: str) -> dict[str, str]:
        """返回指定周期的可用组件"""
        return CYCLE_COMPONENTS.get(cycle, {})

    def download_xpt(
        self, cycle: str, component: str, force: bool = False
    ) -> Optional[Path]:
        """下载指定周期和组件的 XPT 文件

        Args:
            cycle: NHANES 周期，如 "2017-2018"
            component: 组件代码，如 "DEMO", "DIQ"
            force: 是否强制重新下载

        Returns:
            下载文件的路径，失败返回 None
        """
        cycle_components = CYCLE_COMPONENTS.get(cycle)
        if not cycle_components:
            logger.error(f"不支持的周期: {cycle}")
            return None

        filename = cycle_components.get(component)
        if not filename:
            logger.error(f"周期 {cycle} 不支持的组件: {component}")
            logger.info(f"可用组件: {list(cycle_components.keys())}")
            return None

        local_path = self.data_dir / f"{filename}.xpt"
        if local_path.exists() and not force:
            logger.info(f"文件已存在: {local_path}")
            return local_path

        # CDC 数据 URL
        # NHANES 数据实际路径: Nchs/Data/Nhanes/Public/{year}/DataFiles/{FILE}.xpt
        year = cycle.split("-")[0]
        url = f"{self.base_url}/Data/Nhanes/Public/{year}/DataFiles/{filename}.xpt"
        logger.info(f"正在下载: {url}")

        try:
            resp = requests.get(url, timeout=self.timeout)
            resp.raise_for_status()
            local_path.write_bytes(resp.content)
            logger.info(f"下载完成: {local_path} ({len(resp.content) / 1024:.1f} KB)")
            return local_path
        except requests.RequestException as e:
            logger.error(f"下载失败 {url}: {e}")
            return None

    def download_cycle(
        self,
        cycle: str,
        components: list[str] = None,
        force: bool = False,
    ) -> dict[str, Path]:
        """下载指定周期的所有组件

        Args:
            cycle: NHANES 周期
            components: 要下载的组件列表，为 None 则下载全部
            force: 是否强制重新下载

        Returns:
            {组件名: 文件路径} 的字典
        """
        available = self.get_available_components(cycle)
        if components is None:
            components = list(available.keys())

        results = {}
        for comp in components:
            if comp not in available:
                logger.warning(f"周期 {cycle} 无组件 {comp}，跳过")
                continue
            path = self.download_xpt(cycle, comp, force=force)
            if path:
                results[comp] = path

        return results

    def download_all_cycles(
        self,
        cycles: list[str] = None,
        components: list[str] = None,
        force: bool = False,
    ) -> dict[str, dict[str, Path]]:
        """下载多个周期数据

        Returns:
            {周期: {组件: 文件路径}} 的嵌套字典
        """
        if cycles is None:
            cycles = self.get_available_cycles()

        results = {}
        for cycle in cycles:
            results[cycle] = self.download_cycle(cycle, components, force)
        return results
