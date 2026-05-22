"""R 集成桥接层 - 通过 rpy2 在 Python 中调用 R

本模块提供在 Python 中调用 R 代码的统一接口。
rpy2 支持两种模式:
1. 直接模式: 调用 R 函数，返回 Python 对象
2. 脚本模式: 执行 R 脚本字符串
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class RBridge:
    """R 集成桥接器

    使用 rpy2 在 Python 和 R 之间传递数据。
    如果 rpy2 不可用，提供降级警告。
    """

    def __init__(self, r_home: str = None):
        self.r_home = r_home
        self._available = None
        self._r = None

    @property
    def available(self) -> bool:
        """检查 R 和 rpy2 是否可用"""
        if self._available is not None:
            return self._available

        try:
            import rpy2
            self._available = True
        except ImportError:
            self._available = False
            logger.warning("rpy2 未安装，R 集成功能不可用")

        return self._available

    def _ensure_r(self):
        """确保 R 环境已初始化"""
        if not self.available:
            raise RuntimeError(
                "R 环境不可用。请安装 R (https://cran.r-project.org) "
                "和 rpy2 (pip install rpy2)"
            )

        if self._r is None:
            import rpy2.robjects as robjects
            from rpy2.robjects import pandas2ri
            from rpy2.robjects.conversion import localconverter

            if self.r_home:
                os.environ["R_HOME"] = self.r_home

            self._r = robjects
            self._pandas2ri = pandas2ri
            self._localconverter = localconverter

            # 激活 pandas 转换
            pandas2ri.activate()

    def run(self, r_script: str) -> Any:
        """执行 R 脚本

        安全警告: 此方法直接执行传入的 R 代码字符串。调用方必须确保
        r_script 中不包含来自不可信来源的数据，否则存在代码注入风险。

        Args:
            r_script: R 代码字符串

        Returns:
            R 脚本最后一个表达式的返回值
        """
        self._ensure_r()
        logger.debug(f"执行 R 脚本:\n{r_script[:200]}...")
        return self._r.r(r_script)

    def assign(self, name: str, value: Any) -> None:
        """将 Python 变量赋值到 R 环境

        Args:
            name: R 中的变量名
            value: Python 值 (自动转为 R 对象)
        """
        self._ensure_r()
        logger.debug(f"赋值: {name} (类型: {type(value).__name__})")
        self._r.globalenv[name] = value

    def get(self, name: str) -> Any:
        """从 R 环境获取变量值

        Args:
            name: R 中的变量名

        Returns:
            Python 对象
        """
        self._ensure_r()
        return self._r.globalenv.get(name)

    def source(self, file_path: str | Path) -> Any:
        """执行 R 脚本文件"""
        self._ensure_r()
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"R 脚本不存在: {file_path}")
        logger.info(f"执行 R 脚本文件: {file_path}")
        # Windows 反斜杠在 R 字符串中被解释为转义字符，统一用正斜杠
        safe_path = file_path.as_posix()
        return self._r.r(f'source("{safe_path}")')

    def call_function(self, func_name: str, *args, **kwargs) -> Any:
        """调用 R 函数"""
        self._ensure_r()
        func = self._r.r[func_name]
        return func(*args, **kwargs)

    def df_to_r(self, df: pd.DataFrame, name: str = "df") -> None:
        """将 pandas DataFrame 传递到 R"""
        self._ensure_r()
        with self._localconverter(self._r.default_converter + self._pandas2ri.converter):
            r_df = self._pandas2ri.py2rpy(df)
            self._r.globalenv[name] = r_df

    def df_from_r(self, name: str = "df") -> pd.DataFrame:
        """从 R 获取 DataFrame"""
        self._ensure_r()
        with self._localconverter(self._r.default_converter + self._pandas2ri.converter):
            r_df = self._r.globalenv.get(name)
            return self._pandas2ri.rpy2py(r_df)

    def install_packages(self, packages: list[str]) -> None:
        """安装 R 包"""
        self._ensure_r()
        for pkg in packages:
            logger.info(f"安装 R 包: {pkg}")
            self._r.r(f'if (!require("{pkg}", quietly=TRUE)) install.packages("{pkg}")')

    def is_package_installed(self, package: str) -> bool:
        """检查 R 包是否已安装"""
        self._ensure_r()
        return bool(self._r.r(f'require("{package}", quietly=TRUE)'))
