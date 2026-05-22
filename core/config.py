"""配置管理模块 - 从 YAML 加载配置并提供类型安全的访问"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

logger = logging.getLogger(__name__)


@dataclass
class NHANESConfig:
    cdc_base_url: str = "https://wwwn.cdc.gov/Nchs"
    cycles: list[str] = field(default_factory=lambda: ["2017-2018"])
    data_dir: str = "./data/raw/nhanes"
    cache_dir: str = "./data/cache/nhanes"
    components: list[str] = field(default_factory=lambda: ["DEMO", "DIQ", "BPQ", "BMX"])


@dataclass
class UKBConfig:
    data_dir: str = "./data/raw/ukb"
    coding_dir: str = "./data/dictionary/ukb"
    format: str = "csv"
    app_id: Optional[str] = None


@dataclass
class CHARLSConfig:
    data_dir: str = "./data/raw/charls"
    waves: list[str] = field(default_factory=lambda: ["2011", "2013", "2015", "2018"])
    format: str = "dta"


@dataclass
class GBDConfig:
    data_dir: str = "./data/raw/gbd"


@dataclass
class CleaningConfig:
    drop_duplicates: bool = True
    handle_missing: bool = True
    missing_threshold: float = 0.5
    outlier_method: str = "iqr"
    outlier_threshold: float = 3.0


@dataclass
class ImputationConfig:
    method: str = "simple"
    categorical_strategy: str = "mode"
    numerical_strategy: str = "median"


@dataclass
class FeatureEngineeringConfig:
    scaling: str = "standard"


@dataclass
class ProcessingConfig:
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    imputation: ImputationConfig = field(default_factory=ImputationConfig)
    feature_engineering: FeatureEngineeringConfig = field(default_factory=FeatureEngineeringConfig)


@dataclass
class DescriptiveConfig:
    by_groups: Optional[list[str]] = None
    include_missing: bool = True


@dataclass
class SurvivalConfig:
    time_col: Optional[str] = None
    event_col: Optional[str] = None


@dataclass
class MLConfig:
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
    models: list[str] = field(default_factory=lambda: ["logistic_regression", "random_forest"])


@dataclass
class AnalysisConfig:
    descriptive: DescriptiveConfig = field(default_factory=DescriptiveConfig)
    survival: SurvivalConfig = field(default_factory=SurvivalConfig)
    ml: MLConfig = field(default_factory=MLConfig)


@dataclass
class RConfig:
    r_home: Optional[str] = None
    use_docker: bool = False
    docker_image: str = "rocker/r-ver:4.3"


@dataclass
class DatabaseConfig:
    engine: str = "sqlite"
    path: str = "./data/ukb_nhanes.db"


@dataclass
class LoggingConfig:
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


@dataclass
class ProjectConfig:
    name: str = "ukb-nhanes-platform"
    project_id: str = ""
    projects_dir: str = "./projects"
    data_dir: str = "./data"
    output_dir: str = "./output"
    temp_dir: str = "./data/temp"


@dataclass
class Config:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    nhanes: NHANESConfig = field(default_factory=NHANESConfig)
    ukb: UKBConfig = field(default_factory=UKBConfig)
    charls: CHARLSConfig = field(default_factory=CHARLSConfig)
    gbd: GBDConfig = field(default_factory=GBDConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    r: RConfig = field(default_factory=RConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    _path: Optional[Path] = field(default=None, init=False, repr=False)

    @classmethod
    def load(cls, path: str | Path = "config.yaml") -> "Config":
        """从 YAML 文件加载配置"""
        path = Path(path)
        if not path.exists():
            return cls()

        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        config = cls()
        config._path = path
        config._merge(raw or {})
        config._resolve_paths()
        return config

    def _merge(self, raw: dict[str, Any]) -> None:
        """将字典递归合并到配置对象中"""
        for key, value in raw.items():
            if hasattr(self, key):
                attr = getattr(self, key)
                if hasattr(attr, "__dataclass_fields__"):
                    self._merge_into_dataclass(attr, value)
                else:
                    setattr(self, key, value)
            else:
                logger.warning(f"配置文件中存在未知的顶层配置项: '{key}'，已忽略")

    def _merge_into_dataclass(self, obj: Any, raw: dict[str, Any]) -> None:
        """将字典合并到 dataclass 实例"""
        for key, value in raw.items():
            if hasattr(obj, key):
                child = getattr(obj, key)
                if hasattr(child, "__dataclass_fields__"):
                    self._merge_into_dataclass(child, value)
                else:
                    setattr(obj, key, value)
            else:
                type_name = type(obj).__name__
                logger.warning(f"配置项 '{key}' 在 {type_name} 中不存在，已忽略")

    def _resolve_paths(self) -> None:
        """将相对路径转为绝对路径"""
        base = self._path.parent if self._path else Path.cwd()
        for path_field in ["data_dir", "output_dir", "temp_dir", "projects_dir"]:
            val = getattr(self.project, path_field)
            if val and not Path(val).is_absolute():
                setattr(self.project, path_field, str(base / val))

        for prefix, cfg in [("nhanes", self.nhanes), ("ukb", self.ukb), ("charls", self.charls), ("gbd", self.gbd)]:
            for path_field in ["data_dir", "cache_dir", "coding_dir"]:
                if hasattr(cfg, path_field):
                    val = getattr(cfg, path_field)
                    if val and not Path(val).is_absolute():
                        setattr(cfg, path_field, str(base / val))

        db_path = self.database.path
        if db_path and not Path(db_path).is_absolute():
            self.database.path = str(base / db_path)

    def ensure_dirs(self) -> None:
        """确保所有数据目录存在"""
        dirs = [
            self.project.data_dir,
            self.project.temp_dir,
            self.nhanes.data_dir,
            self.nhanes.cache_dir,
            self.ukb.data_dir,
            self.ukb.coding_dir,
            self.charls.data_dir,
            self.gbd.data_dir,
        ]
        for d in dirs:
            Path(d).mkdir(parents=True, exist_ok=True)

    def save(self, path: str | Path) -> None:
        """将当前配置保存到 YAML 文件

        路径字段会被转换为相对于配置文件所在目录的相对路径，
        确保配置文件可移植。
        """
        path = Path(path)
        base = path.parent.resolve()

        raw = {}
        for field_name in self.__dataclass_fields__:
            if field_name.startswith("_"):
                continue
            raw[field_name] = self._to_dict(getattr(self, field_name), base)

        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(raw, f, default_flow_style=False, allow_unicode=True)

    @staticmethod
    def _to_dict(obj: Any, base: Path = None) -> Any:
        """将 dataclass 转为字典

        如果提供了 base 路径，则对于名称以 _dir 或 path 结尾且值为绝对路径
        的字符串字段，将其转换为相对路径。
        """
        if hasattr(obj, "__dataclass_fields__"):
            return {
                field_name: Config._to_dict(getattr(obj, field_name), base)
                for field_name in obj.__dataclass_fields__
            }
        if isinstance(obj, list):
            return [Config._to_dict(item, base) for item in obj]
        if base and isinstance(obj, str) and Path(obj).is_absolute():
            try:
                rel = Path(obj).resolve().relative_to(base)
                return "./" + rel.as_posix()
            except ValueError:
                pass
        return obj

    # ---- 项目文件夹管理 ----

    def scaffold_project(
        self, title: str = "", description: str = ""
    ) -> Path:
        """创建项目文件夹结构，返回项目根目录路径。

        目录结构::

            projects/PROJ_0001/
                metadata.yaml
                config.yaml
                raw/
                processed/
                output/
                    figures/
                    reports/
                    models/

        如果 project_id 尚未设置，自动分配下一个序号。
        """
        if not self.project.project_id:
            self.project.project_id = self._next_project_id()

        proj_root = self._project_root()

        # 创建子目录
        subdirs = [
            "raw",
            "processed",
            "output/figures",
            "output/reports",
            "output/models",
        ]
        for sd in subdirs:
            (proj_root / sd).mkdir(parents=True, exist_ok=True)

        # 重定向所有数据/输出路径到项目文件夹
        self.project.data_dir = str(proj_root / "processed")
        self.project.output_dir = str(proj_root / "output")
        self.project.temp_dir = str(proj_root / "processed" / ".tmp")
        self.nhanes.data_dir = str(proj_root / "raw" / "nhanes")
        self.nhanes.cache_dir = str(proj_root / "raw" / ".cache" / "nhanes")
        self.ukb.data_dir = str(proj_root / "raw" / "ukb")
        self.ukb.coding_dir = str(proj_root / "raw" / "dictionary" / "ukb")
        self.charls.data_dir = str(proj_root / "raw" / "charls")
        self.database.path = str(proj_root / "processed" / "ukb_nhanes.db")

        # 写入项目元数据
        import datetime as _dt
        meta = {
            "project_id": self.project.project_id,
            "title": title or f"Analysis {self.project.project_id}",
            "description": description,
            "created_at": _dt.datetime.now().isoformat(),
            "data_sources": [],
        }
        with open(proj_root / "metadata.yaml", "w", encoding="utf-8") as f:
            yaml.dump(meta, f, allow_unicode=True, default_flow_style=False)

        # 保存项目级配置快照
        self.save(proj_root / "config.yaml")
        self._path = proj_root / "config.yaml"

        logger.info(f"项目文件夹已创建: {proj_root} (id={self.project.project_id})")
        return proj_root

    def _project_root(self) -> Path:
        """返回当前项目根目录"""
        return Path(self.project.projects_dir) / self.project.project_id

    def _next_project_id(self) -> str:
        """自动分配下一个项目编号"""
        projects_root = Path(self.project.projects_dir)
        if not projects_root.exists():
            return "PROJ_0001"
        existing = [
            d.name for d in projects_root.iterdir()
            if d.is_dir() and d.name.startswith("PROJ_")
        ]
        if not existing:
            return "PROJ_0001"
        max_num = 0
        for name in existing:
            try:
                num = int(name.split("_")[1])
                max_num = max(max_num, num)
            except (IndexError, ValueError):
                continue
        return f"PROJ_{max_num + 1:04d}"

    @staticmethod
    def list_projects(projects_dir: str = "./projects") -> list[dict]:
        """列出所有项目及其元数据"""
        root = Path(projects_dir)
        if not root.exists():
            return []
        projects = []
        for d in sorted(root.iterdir()):
            if not d.is_dir() or not d.name.startswith("PROJ_"):
                continue
            meta_path = d / "metadata.yaml"
            meta = {}
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = yaml.safe_load(f) or {}
            projects.append({
                "id": d.name,
                "path": str(d),
                **meta,
            })
        return projects
