"""数据库模块测试"""

import os
import pandas as pd
import pytest
from core.database import Database


def test_database_creation(tmpdir):
    """测试数据库创建"""
    db_path = os.path.join(str(tmpdir), "test.db")
    db = Database(db_path)
    # 触发连接创建（SQLite 文件在首次连接时创建）
    _ = db.conn
    assert os.path.exists(db_path)
    db.close()


def test_write_and_read_table(tmpdir):
    """测试写入和读取表"""
    db_path = tmpdir / "test.db"
    db = Database(str(db_path))

    df = pd.DataFrame({
        "id": [1, 2, 3],
        "value": [10.0, 20.0, 30.0],
        "label": ["a", "b", "c"],
    })
    db.write_table("test_table", df)

    read_df = db.read_table("test_table")
    assert len(read_df) == 3
    assert list(read_df["id"]) == [1, 2, 3]
    assert list(read_df["value"]) == [10.0, 20.0, 30.0]

    db.close()


def test_table_exists(tmpdir):
    """测试表存在检查"""
    db_path = tmpdir / "test.db"
    db = Database(str(db_path))

    assert not db.table_exists("nonexistent")

    df = pd.DataFrame({"x": [1, 2]})
    db.write_table("exists_table", df)
    assert db.table_exists("exists_table")

    db.close()


def test_list_tables(tmpdir):
    """测试列出所有表"""
    db_path = tmpdir / "test.db"
    db = Database(str(db_path))

    assert db.list_tables() == []

    db.write_table("a", pd.DataFrame({"x": [1]}))
    db.write_table("b", pd.DataFrame({"y": [2]}))

    tables = db.list_tables()
    assert "a" in tables
    assert "b" in tables

    db.close()


def test_drop_table(tmpdir):
    """测试删除表"""
    db_path = tmpdir / "test.db"
    db = Database(str(db_path))

    db.write_table("temp", pd.DataFrame({"x": [1]}))
    assert db.table_exists("temp")

    db.drop_table("temp")
    assert not db.table_exists("temp")

    db.close()


def test_get_row_count(tmpdir):
    """测试获取行数"""
    db_path = tmpdir / "test.db"
    db = Database(str(db_path))

    df = pd.DataFrame({"id": range(100)})
    db.write_table("big_table", df)
    assert db.get_row_count("big_table") == 100

    db.close()


def test_get_table_info(tmpdir):
    """测试获取表结构信息"""
    db_path = tmpdir / "test.db"
    db = Database(str(db_path))

    df = pd.DataFrame({
        "name": ["text"],
        "age": [25],
        "score": [98.5],
    })
    db.write_table("info_table", df)

    info = db.get_table_info("info_table")
    assert len(info) == 3  # 3 列
    names = info["name"].tolist()
    assert "name" in names
    assert "age" in names
    assert "score" in names

    db.close()


def test_execute_raw_sql(tmpdir):
    """测试执行原始 SQL"""
    db_path = tmpdir / "test.db"
    db = Database(str(db_path))

    db.write_table("data", pd.DataFrame({"x": [1, 2, 3, 4, 5]}))
    cursor = db.execute("SELECT COUNT(*) FROM [data]")
    assert cursor.fetchone()[0] == 5

    db.close()


def test_context_manager(tmpdir):
    """测试上下文管理器"""
    db_path = tmpdir / "test.db"
    with Database(str(db_path)) as db:
        db.write_table("ctx_test", pd.DataFrame({"v": [1]}))
        assert db.table_exists("ctx_test")
    # 退出上下文后连接应关闭
