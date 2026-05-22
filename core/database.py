"""本地数据持久化层 - SQLite 存储管理"""

from __future__ import annotations

import logging
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# 表名白名单：仅允许字母、数字、下划线，以字母或下划线开头
_TABLE_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def _validate_table_name(name: str) -> None:
    """验证表名是否合法，防止 SQL 注入"""
    if not _TABLE_NAME_RE.match(name):
        raise ValueError(
            f"无效的表名: '{name}'。表名只能包含字母、数字和下划线，"
            "且必须以字母或下划线开头。"
        )


class Database:
    """SQLite 数据库管理器，提供表级 CRUD 操作"""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def table_exists(self, name: str) -> bool:
        """检查表是否存在"""
        _validate_table_name(name)
        cursor = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)
        )
        return cursor.fetchone() is not None

    def list_tables(self) -> list[str]:
        """列出所有表"""
        cursor = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        return [row[0] for row in cursor.fetchall()]

    def write_table(
        self, name: str, df: pd.DataFrame, if_exists: str = "replace"
    ) -> None:
        """将 DataFrame 写入数据库表"""
        _validate_table_name(name)
        df.to_sql(name, self.conn, if_exists=if_exists, index=False)
        self.conn.commit()
        logger.debug(f"表写入: {name} ({df.shape[0]} 行, {df.shape[1]} 列)")

    def read_table(self, name: str, limit: int = None) -> pd.DataFrame:
        """从数据库读取表

        Args:
            name: 表名
            limit: 可选，限制返回行数
        """
        _validate_table_name(name)
        sql = f"SELECT * FROM [{name}]"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        return pd.read_sql(sql, self.conn)

    def get_table_info(self, name: str) -> pd.DataFrame:
        """获取表结构信息"""
        _validate_table_name(name)
        cursor = self.conn.execute(f"PRAGMA table_info([{name}])")
        columns = ["cid", "name", "type", "notnull", "dflt_value", "pk"]
        return pd.DataFrame(cursor.fetchall(), columns=columns)

    def get_row_count(self, name: str) -> int:
        """获取表行数"""
        _validate_table_name(name)
        cursor = self.conn.execute(f"SELECT COUNT(*) FROM [{name}]")
        return cursor.fetchone()[0]

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        """执行原始 SQL

        警告: 此方法直接执行传入的 SQL 语句。调用方必须确保
        SQL 字符串不包含来自不可信来源的内容，以避免 SQL 注入风险。
        """
        return self.conn.execute(sql, params)

    def drop_table(self, name: str) -> None:
        """删除表"""
        _validate_table_name(name)
        self.conn.execute(f"DROP TABLE IF EXISTS [{name}]")
        self.conn.commit()
        logger.debug(f"表已删除: {name}")

    def vacuum(self) -> None:
        """压缩数据库"""
        self.conn.execute("VACUUM")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
