"""缓存模块测试"""

import pandas as pd
from core.cache import DataCache


def test_cache_set_and_get(tmpdir):
    """测试缓存设置和获取"""
    cache = DataCache(str(tmpdir / "cache"))

    df = pd.DataFrame({"id": [1, 2, 3], "value": [10, 20, 30]})
    cache.set("test_key", df)

    retrieved = cache.get("test_key")
    assert retrieved is not None
    assert len(retrieved) == 3
    assert list(retrieved["id"]) == [1, 2, 3]


def test_cache_exists(tmpdir):
    """测试缓存存在检查"""
    cache = DataCache(str(tmpdir / "cache"))

    assert not cache.exists("nonexistent")

    cache.set("existing", pd.DataFrame({"x": [1]}))
    assert cache.exists("existing")
    assert "existing" in cache


def test_cache_remove(tmpdir):
    """测试缓存删除"""
    cache = DataCache(str(tmpdir / "cache"))

    cache.set("temp", pd.DataFrame({"x": [1]}))
    assert cache.exists("temp")

    cache.remove("temp")
    assert not cache.exists("temp")


def test_cache_clear(tmpdir):
    """测试清空缓存"""
    cache = DataCache(str(tmpdir / "cache"))

    cache.set("a", pd.DataFrame({"x": [1]}))
    cache.set("b", pd.DataFrame({"y": [2]}))
    assert len(cache.list_cache()) == 2

    cache.clear()
    assert len(cache.list_cache()) == 0


def test_cache_list(tmpdir):
    """测试列出缓存"""
    cache = DataCache(str(tmpdir / "cache"))

    cache.set("key1", pd.DataFrame({"v": [1]}), metadata={"source": "test"})
    cache.set("key2", pd.DataFrame({"v": [2]}))

    entries = cache.list_cache()
    assert len(entries) == 2
    # 验证原始 key 在 metadata 中
    orig_keys = [e["key"] for e in entries]
    assert len(orig_keys) == 2


def test_cache_metadata(tmpdir):
    """测试缓存元数据"""
    cache = DataCache(str(tmpdir / "cache"))

    meta = {"source": "nhanes", "version": "2017-2018"}
    cache.set("meta_test", pd.DataFrame({"x": [1, 2]}), metadata=meta)

    stored_meta = cache.get_metadata("meta_test")
    assert stored_meta is not None
    assert stored_meta["metadata"]["source"] == "nhanes"


def test_cache_persistence(tmpdir):
    """测试缓存持久化（元数据在重新加载后仍存在）"""
    cache_dir = tmpdir / "persist_cache"
    cache = DataCache(str(cache_dir))
    cache.set("persist", pd.DataFrame({"v": [42]}))

    # 创建新的缓存实例指向同一目录
    cache2 = DataCache(str(cache_dir))
    assert cache2.exists("persist")
    retrieved = cache2.get("persist")
    assert retrieved["v"].iloc[0] == 42
