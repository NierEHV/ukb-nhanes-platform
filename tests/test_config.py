"""配置管理模块测试"""

import os
import tempfile
from pathlib import Path

import yaml
from core.config import Config


def test_config_defaults():
    """测试默认配置"""
    cfg = Config()
    assert cfg.project.name == "ukb-nhanes-platform"
    assert cfg.database.engine == "sqlite"
    assert cfg.nhanes.cdc_base_url == "https://wwwn.cdc.gov/Nchs"
    assert cfg.processing.cleaning.missing_threshold == 0.5
    assert cfg.analysis.ml.test_size == 0.2


def test_config_load_from_file():
    """测试从 YAML 文件加载配置"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump({
            "project": {"name": "test-project"},
            "database": {"path": "./test.db"},
            "nhanes": {"cycles": ["2017-2018"]},
        }, f)
        f_path = f.name

    try:
        cfg = Config.load(f_path)
        assert cfg.project.name == "test-project"
        assert "2017-2018" in cfg.nhanes.cycles
    finally:
        os.unlink(f_path)


def test_config_ensure_dirs(tmpdir):
    """测试目录创建"""
    cfg = Config()
    cfg.project.data_dir = str(tmpdir / "data")
    cfg.nhanes.data_dir = str(tmpdir / "data" / "nhanes")
    cfg.ukb.data_dir = str(tmpdir / "data" / "ukb")

    cfg.ensure_dirs()

    assert Path(tmpdir / "data").exists()
    assert Path(tmpdir / "data" / "nhanes").exists()
    assert Path(tmpdir / "data" / "ukb").exists()


def test_config_path_resolution(tmpdir):
    """测试相对路径解析"""
    config_path = tmpdir.join("config.yaml")
    config_path.write(yaml.dump({
        "project": {"data_dir": "./data"},
        "nhanes": {"data_dir": "./data/raw/nhanes"},
    }))

    cfg = Config.load(str(config_path))
    # 相对路径应该被解析为相对于配置文件所在目录的绝对路径
    assert str(tmpdir.join("data")).replace("\\", "/") in cfg.project.data_dir.replace("\\", "/")


def test_config_save_and_reload(tmpdir):
    """测试配置保存和重新加载"""
    output_path = tmpdir / "saved_config.yaml"
    cfg = Config()
    cfg.project.name = "saved-project"
    cfg.save(str(output_path))

    assert output_path.exists()

    loaded = Config.load(str(output_path))
    assert loaded.project.name == "saved-project"
