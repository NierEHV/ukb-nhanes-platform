#!/usr/bin/env bash
# UK Biobank / NHANES 数据挖掘平台安装脚本
# 支持 Linux, macOS, Windows (Git Bash)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== UK Biobank / NHANES 数据挖掘平台安装 ==="

# ---- Python 环境 ----
echo ""
echo "[1/4] 设置 Python 虚拟环境..."

if [ ! -d "venv" ]; then
    python3 -m venv venv 2>/dev/null || python -m venv venv
    echo "  虚拟环境已创建"
fi

source venv/bin/activate 2>/dev/null || source venv/Scripts/activate 2>/dev/null || \
    . venv/bin/activate

echo "  安装 Python 依赖..."
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo "  ✅ Python 依赖安装完成"

# ---- R 环境 ----
echo ""
echo "[2/4] 检查 R 环境..."

if command -v R &> /dev/null; then
    echo "  ✅ R 已安装: $(R --version | head -1)"
    echo "  安装 R 包..."
    R -e 'for(pkg in c("survival", "survminer", "survey", "tableone", "dplyr", "ggplot2")) {
        if(!require(pkg, quietly=TRUE)) install.packages(pkg, repos="https://cloud.r-project.org")
    }' 2>&1 | tail -5
    echo "  ✅ R 包安装完成"
else
    echo "  ⚠️  R 未检测到。安装指南:"
    echo "     Windows: https://cran.r-project.org/bin/windows/base/"
    echo "     macOS:   brew install r"
    echo "     Linux:   sudo apt install r-base"
    echo "  后续可通过 rpy2 集成 R 功能"
fi

# ---- 数据目录 ----
echo ""
echo "[3/4] 创建数据目录..."
mkdir -p data/raw/nhanes data/raw/ukb data/raw/gbd data/raw/charls data/processed data/dictionary
mkdir -p data/cache/nhanes data/temp output
echo "  ✅ 数据目录已创建"

# ---- 验证安装 ----
echo ""
echo "[4/4] 验证安装..."
python -c "
from core.config import Config
cfg = Config.load()
print(f'  ✅ 配置加载成功')

from core.database import Database
from core.cache import DataCache
from core.pipeline import Pipeline
print(f'  ✅ 核心模块导入成功')

from connectors.nhanes.downloader import NHANESDownloader
from connectors.nhanes.parser import NHANESParser
from connectors.ukb.loader import UKBLoader
from connectors.ukb.decoder import UKBDecoder
from connectors.harmonizer import Harmonizer
print(f'  ✅ 数据接入模块导入成功')

from processing.cleaning import DataCleaner
from processing.imputation import Imputer
from processing.feature_engineering import FeatureEngineer
print(f'  ✅ 数据处理模块导入成功')

from analysis.descriptive import DescriptiveAnalysis
from analysis.association import AssociationAnalysis
from analysis.survival import SurvivalAnalysis
from analysis.cross_cohort import CrossCohortAnalysis
from analysis.ml.models import MLPipeline
print(f'  ✅ 分析模块导入成功')

from connectors.gbd.loader import GBDLoader, BurdenBenchmark
print(f'  ✅ GBD 连接器导入成功')

from viz.static_plots import StaticPlotter
print(f'  ✅ 可视化模块导入成功')

from r_bridge.runner import RBridge
print(f'  ✅ R 桥接模块导入成功')

from reports.generator import ReportGenerator
print(f'  ✅ 报告模块导入成功')

print()
print(f'  🎉 所有模块验证通过!')
"

echo ""
echo "=== 安装完成! ==="
echo ""
echo "快速开始:"
echo "  cd $SCRIPT_DIR"
echo "  source venv/bin/activate  (Windows: venv\\Scripts\\activate)"
echo "  python cli.py info                 查看平台信息"
echo "  python cli.py download-nhanes      下载 NHANES 数据"
echo "  python cli.py parse-nhanes         解析 NHANES 数据"
echo "  python cli.py train                 训练机器学习模型"
echo ""
