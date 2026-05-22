"""数据缓存层 - 基于 Parquet 的文件缓存"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class DataCache:
    """本地数据缓存，以 Parquet 格式存储中间处理结果"""

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._meta_path = self.cache_dir / "_metadata.json"
        self._metadata: dict[str, dict[str, Any]] = self._load_metadata()

    def _load_metadata(self) -> dict[str, dict[str, Any]]:
        if self._meta_path.exists():
            with open(self._meta_path) as f:
                return json.load(f)
        return {}

    def _save_metadata(self) -> None:
        with open(self._meta_path, "w") as f:
            json.dump(self._metadata, f, indent=2)

    def _make_key(self, key: str) -> str:
        """将键转为安全的文件名"""
        return hashlib.md5(key.encode()).hexdigest()

    def get(self, key: str) -> Optional[pd.DataFrame]:
        """从缓存获取数据"""
        file_key = self._make_key(key)
        cache_file = self.cache_dir / f"{file_key}.parquet"
        if cache_file.exists():
            logger.debug(f"缓存命中: {key}")
            return pd.read_parquet(cache_file)
        logger.debug(f"缓存未命中: {key}")
        return None

    def set(self, key: str, df: pd.DataFrame, metadata: Optional[dict[str, Any]] = None) -> None:
        """将数据存入缓存"""
        file_key = self._make_key(key)
        cache_file = self.cache_dir / f"{file_key}.parquet"
        df.to_parquet(cache_file, index=False)
        self._metadata[key] = {
            "key": file_key,
            "shape": list(df.shape),
            "columns": list(df.columns),
            "metadata": metadata or {},
        }
        self._save_metadata()
        logger.debug(f"缓存写入: {key} ({df.shape[0]} 行)")

    def exists(self, key: str) -> bool:
        """检查缓存是否存在"""
        file_key = self._make_key(key)
        return (self.cache_dir / f"{file_key}.parquet").exists()

    def get_metadata(self, key: str) -> Optional[dict[str, Any]]:
        """获取缓存元数据"""
        return self._metadata.get(key)

    def remove(self, key: str) -> None:
        """移除缓存"""
        file_key = self._make_key(key)
        cache_file = self.cache_dir / f"{file_key}.parquet"
        if cache_file.exists():
            cache_file.unlink()
        self._metadata.pop(key, None)
        self._save_metadata()

    def clear(self) -> None:
        """清空所有缓存"""
        parquets = list(self.cache_dir.glob("*.parquet"))
        for f in parquets:
            f.unlink()
        self._metadata.clear()
        self._save_metadata()
        logger.info(f"缓存已清空: {len(parquets)} 个文件")

    def list_cache(self) -> list[dict[str, Any]]:
        """列出所有缓存条目"""
        return [
            {"key": k, **v}
            for k, v in sorted(self._metadata.items())
        ]

    def __contains__(self, key: str) -> bool:
        return self.exists(key)
