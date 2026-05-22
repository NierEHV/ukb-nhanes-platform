"""UK Biobank 编码解码器

UKB 的类别变量使用编码系统，编码定义在 HTML 编码文件中。
本模块负责解析编码文件并将编码值解码为可读标签。

参考: LUKB 的编码解析逻辑
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class UKBDecoder:
    """UK Biobank 编码解码器"""

    def __init__(self, coding_dir: str | Path = "./data/dictionary/ukb"):
        self.coding_dir = Path(coding_dir)
        self.coding_dir.mkdir(parents=True, exist_ok=True)
        self._codings: dict[str, dict[str, str]] = {}

    @staticmethod
    def parse_coding_html(html_content: str) -> Optional[dict[str, str]]:
        """解析 UKB 编码 HTML 文件

        UKB 编码文件格式:
        <table>
          <tr><th>Value</th><th>Meaning</th></tr>
          <tr><td>0</td><td>No</td></tr>
          <tr><td>1</td><td>Yes</td></tr>
        </table>
        """
        coding = {}

        # 尝试匹配表格行
        row_pattern = re.compile(
            r"<tr>\s*<td[^>]*>(.*?)</td>\s*<td[^>]*>(.*?)</td>\s*</tr>",
            re.IGNORECASE | re.DOTALL,
        )

        matches = row_pattern.findall(html_content)
        if not matches:
            # 尝试备选模式
            row_pattern2 = re.compile(
                r"<tr>\s*<td>(.*?)</td>\s*<td>(.*?)</td>\s*</tr>",
                re.IGNORECASE | re.DOTALL,
            )
            matches = row_pattern2.findall(html_content)

        for value, meaning in matches:
            value = value.strip()
            meaning = meaning.strip()
            # 跳过表头
            if value.lower() == "value" or meaning.lower() == "meaning":
                continue
            # 清理 HTML 标签
            value = re.sub(r"<[^>]+>", "", value).strip()
            meaning = re.sub(r"<[^>]+>", "", meaning).strip()
            if value and meaning:
                coding[value] = meaning

        return coding if coding else None

    def load_coding(self, coding_id: str | int) -> Optional[dict[str, str]]:
        """加载指定编码 ID 的映射

        首先检查内存缓存，然后检查本地文件，最后尝试在线获取。
        """
        coding_id = str(coding_id)
        if coding_id in self._codings:
            return self._codings[coding_id]

        # 检查本地文件
        local_file = self.coding_dir / f"coding_{coding_id}.html"
        if local_file.exists():
            html = local_file.read_text(encoding="utf-8")
            coding = self.parse_coding_html(html)
            if coding:
                self._codings[coding_id] = coding
                return coding

        logger.warning(f"编码 {coding_id} 未找到")
        return None

    def load_codings_from_dir(self, directory: str | Path = None) -> int:
        """从目录批量加载编码文件"""
        if directory is None:
            directory = self.coding_dir
        directory = Path(directory)

        count = 0
        for f in sorted(directory.glob("coding_*.html")):
            coding_id = f.stem.replace("coding_", "")
            html = f.read_text(encoding="utf-8")
            coding = self.parse_coding_html(html)
            if coding:
                self._codings[coding_id] = coding
                count += 1

        logger.info(f"已加载 {count} 个编码映射")
        return count

    def decode_value(
        self, coding_id: str | int, value: Any
    ) -> str:
        """将编码值解码为可读标签"""
        coding = self.load_coding(coding_id)
        if coding is None:
            return str(value)

        str_value = str(value) if pd.notna(value) else ""
        return coding.get(str_value, str(value))

    def decode_series(
        self, series: pd.Series, coding_id: str | int
    ) -> pd.Series:
        """将 Series 的编码值解码为标签"""
        coding = self.load_coding(coding_id)
        if coding is None:
            logger.warning(f"编码 {coding_id} 未找到，返回原始值")
            return series

        s = series.astype(str)
        return s.map(coding).where(series.notna(), series).fillna(s)

    def add_coding(
        self, coding_id: str | int, mapping: dict[str, str]
    ) -> None:
        """手动添加编码映射"""
        self._codings[str(coding_id)] = mapping

    def list_available_codings(self) -> list[str]:
        """列出可用的编码列表"""
        codings = list(self._codings.keys())
        # 也扫描本地文件
        for f in self.coding_dir.glob("coding_*.html"):
            coding_id = f.stem.replace("coding_", "")
            if coding_id not in self._codings:
                codings.append(coding_id)
        return sorted(codings)

    def get_coding_summary(self, coding_id: str | int) -> Optional[pd.DataFrame]:
        """获取编码映射的汇总表"""
        coding = self.load_coding(coding_id)
        if not coding:
            return None
        return pd.DataFrame([
            {"code": k, "label": v} for k, v in coding.items()
        ])
