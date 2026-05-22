# UK Biobank / NHANES / CHARLS / GBD 多数据库挖掘平台

> 本地化流行病学数据挖掘工作流，支持 **NHANES**（美国）、**UK Biobank**（英国）、**CHARLS**（中国）个体级数据 + **GBD**（全球疾病负担）聚合数据。从下载到出版级图表，全流程自动化。

---

## 目录

1. [这是什么？](#1-这是什么)
2. [环境要求](#2-环境要求)
3. [安装步骤（5 分钟）](#3-安装步骤5-分钟)
4. [快速开始（10 分钟体验完整流程）](#4-快速开始10-分钟体验完整流程)
5. [详细功能指南](#5-详细功能指南)
6. [场景教程](#6-场景教程)
7. [常见问题（FAQ）](#7-常见问题faq)
8. [项目结构说明](#8-项目结构说明)
9. [技术支持和反馈](#9-技术支持和反馈)

---

## 1. 这是什么？

本平台为医学和流行病学研究提供一站式的数据分析工具链：

| 功能 | 说明 |
|------|------|
| 数据下载 | 从 CDC 官网自动下载 NHANES 公开数据 |
| 格式转换 | XPT / DTA / CSV → Parquet 统一格式 |
| 自动清洗 | 缺失值、异常值、重复数据处理 |
| 统计分析 | 描述性统计、关联分析、回归分析、生存分析 |
| 跨库 Meta 分析 | 多队列逆方差加权 + DerSimonian-Laird 随机效应 |
| GBD 基准比对 | 队列患病率 vs GBD 全球/区域估计 |
| 机器学习 | 分类 / 回归模型训练与评估 |
| 出版级图表 | Nature 期刊标准（Arial, 300 DPI, SVG 可编辑） |
| 报告生成 | 一键生成 HTML 分析报告 |

### 数据来源

| 数据库 | 类型 | 覆盖人群 | 获取方式 |
|--------|------|---------|---------|
| **NHANES** | 个体级 | 美国人群 | CDC 公开免费下载 |
| **UK Biobank** | 个体级 | 英国 50 万人群 | 需申请批准 |
| **CHARLS** | 个体级 | 中国 45 岁+人群 | 北京大学公开申请 |
| **GBD** | 聚合级 | 全球 204 国家/地区 | IHME 网站下载 CSV |

---

## 2. 环境要求

### 最低配置

| 项目 | 要求 |
|------|------|
| **操作系统** | Windows 10/11、macOS、Linux |
| **Python** | 3.8 或更高版本 |
| **磁盘空间** | 至少 2GB 可用空间 |
| **网络** | 需要能访问 GitHub 和 CDC 官网 |

### 检查 Python 是否已安装

**Windows 用户**：
1. 按 `Win + R`，输入 `cmd`，回车
2. 输入以下命令：

```bash
python --version
pip --version
```

如果显示类似 `Python 3.8.x` 的信息，说明 Python 已安装。否则请先安装 Python：

> **没有 Python？→** https://www.python.org/downloads/ 下载 Python 3.8+，安装时**务必勾选** "Add Python to PATH"。

---

## 3. 安装步骤（5 分钟）

### 第一步：进入项目目录

```bash
cd /path/to/ukb-nhanes-platform
```

### 第二步：一键安装（推荐）

```bash
# Windows Git Bash / Linux / macOS
bash install.sh
```

安装脚本自动完成：
- 创建 Python 虚拟环境
- 安装所有依赖包
- 创建数据目录（含 GBD、CHARLS）
- 验证所有模块导入

### 手动安装

```bash
# 1. 创建虚拟环境
python -m venv venv

# 2. 激活虚拟环境
# Windows:
source venv/Scripts/activate
# macOS / Linux:
# source venv/bin/activate

# 3. 安装依赖
pip install --upgrade pip
pip install -r requirements.txt

# 4. 创建数据目录
mkdir -p data/raw/nhanes data/raw/ukb data/raw/gbd data/raw/charls data/processed data/dictionary
mkdir -p data/cache/nhanes data/temp output
```

### 第三步：验证安装

```bash
python cli.py info
```

看到平台信息界面即安装成功。

---

## 4. 快速开始（10 分钟体验完整流程）

即使没有真实数据，也可以通过模拟数据体验完整分析流程。

### 4.1 激活环境（每次使用前都要执行）

```bash
cd /path/to/ukb-nhanes-platform
source venv/Scripts/activate   # Windows
# source venv/bin/activate     # macOS / Linux
```

### 4.2 生成测试数据

```bash
# UKB 风格模拟数据
python cli.py create-sample-ukb --n-rows 1000

# CHARLS 风格模拟数据
python cli.py create-sample-charls --n-rows 500
```

### 4.3 生成分析报告

```bash
python cli.py report -i data/raw/ukb/ukb_sample.csv
```

用浏览器打开 `output/` 目录下生成的 `.html` 文件即可查看报告。

### 4.4 跨数据库联合分析（端到端）

```bash
python run_joint_analysis.py
```

运行 3 队列（NHANES / UKB / CHARLS）的完整联合分析：数据生成 → 变量对齐 → Meta 回归 → 森林图 → GBD 基准比对。所有输出在 `output/joint_analysis/`。

### 4.5 Python 交互式分析

```python
import pandas as pd
from core.config import Config
from processing.cleaning import DataCleaner
from processing.imputation import Imputer
from processing.feature_engineering import FeatureEngineer
from analysis.descriptive import DescriptiveAnalysis
from analysis.association import AssociationAnalysis
from reports.generator import ReportGenerator

# 加载数据
cfg = Config.load()
df = pd.read_csv('data/raw/ukb/ukb_sample.csv')

# 清洗 → 插补 → 特征工程
cleaner = DataCleaner(missing_threshold=0.5)
df = cleaner.clean(df)
df = Imputer(numerical_strategy='median').fit_transform(df)
df = FeatureEngineer(scaling='standard').create_derived_features(df)

# 描述性统计
desc = DescriptiveAnalysis()
print(desc.summarize(df).head(10))

# 逻辑回归
assoc = AssociationAnalysis()
lr = assoc.logistic_regression(df, 'diabetes', ['age', 'bmi', 'gender', 'smoking'])
print(lr[['variable', 'or', 'p_value']])

# 生成报告
report = ReportGenerator(title='快速体验报告')
report.add_text(f'样本量: {len(df)}, 变量数: {len(df.columns)}')
report.add_table(desc.summarize(df), title='描述性统计')
print(f"报告: {report.generate_html()}")
```

---

## 5. 详细功能指南

### 5.1 下载 NHANES 真实数据

```bash
# 下载 2017-2018 周期所有组件
python cli.py download-nhanes --cycle 2017-2018

# 只下载特定组件
python cli.py download-nhanes --cycle 2017-2018 --components DEMO DIQ BMX

# 下载多个周期
python cli.py download-nhanes --cycle 2015-2016
```

**可用周期**：`2017-2018`、`2015-2016`、`2013-2014`

**常用组件**：

| 组件代码 | 含义 | 包含内容 |
|---------|------|---------|
| `DEMO` | 人口学 | 年龄、性别、种族、教育、收入 |
| `DIQ` | 糖尿病 | 血糖、胰岛素使用、糖尿病史 |
| `BPQ` | 血压 | 血压测量值、高血压史 |
| `BMX` | 身体测量 | 身高、体重、BMI、腰围 |
| `MCQ` | 医疗条件 | 心脏病、中风、癌症等病史 |
| `SMQ` | 吸烟 | 吸烟状态、吸烟量 |
| `ALQ` | 饮酒 | 饮酒频率、饮酒量 |

### 5.2 数据清洗

```bash
python cli.py clean -i data/nhanes_2017_2018.parquet
```

清洗参数在 `config.yaml` 中配置。包含三步：
1. **去重**：删除完全相同的重复行
2. **处理高缺失列**：缺失超过阈值的列自动删除
3. **异常值检测**：IQR / Z-score 方法标记异常值

### 5.3 数据持久化（SQLite）

```python
from core.database import Database

db = Database('data/ukb_nhanes.db')
db.write_table('my_analysis', df_result)   # 保存
df = db.read_table('my_analysis')          # 读取
print(db.list_tables())                    # 列出所有表
print(db.get_row_count('my_analysis'))     # 行数
db.close()
```

### 5.4 数据缓存

```python
from core.cache import DataCache

cache = DataCache('data/cache/nhanes')
df = cache.get('my_processed_data')        # 尝试读取缓存
if df is None:
    df = do_expensive_computation()
    cache.set('my_processed_data', df)     # 写入缓存
cache.clear()
```

### 5.5 管道流水线

```python
from core.pipeline import Pipeline, PipelineStage

def step1_load(context):
    df = pd.read_csv('data/raw/ukb/ukb_sample.csv')
    context['df'] = df
    return {'rows': len(df)}

def step2_clean(context):
    from processing.cleaning import DataCleaner
    context['df'] = DataCleaner().clean(context['df'])
    return {'rows_after': len(context['df'])}

def step3_analyze(context):
    from analysis.descriptive import DescriptiveAnalysis
    return {'summary': DescriptiveAnalysis().summarize(context['df'])}

pipeline = Pipeline(name='我的分析流程')
pipeline.add_stages(
    PipelineStage('load', step1_load, description='加载数据'),
    PipelineStage('clean', step2_clean, depends_on=['load'], description='清洗'),
    PipelineStage('analyze', step3_analyze, depends_on=['clean'], description='分析'),
)
results = pipeline.run()
print(pipeline.summary())
```

### 5.6 生存分析

```python
from analysis.survival import SurvivalAnalysis

sa = SurvivalAnalysis(use_r=False)  # Python 版本，无需 R

# Kaplan-Meier 生存曲线
km = sa.kaplan_meier(df, time_col='survival_time', event_col='death', group_col='smoking')
median = sa.median_survival_time(km)
print(f"中位生存时间: {median}")

# Cox 回归
cox = sa.cox_ph(df, 'survival_time', 'death', ['age', 'bmi', 'smoking'])
print(cox[['variable', 'hr', 'p_value']])
```

### 5.7 机器学习

```bash
# 命令行
python cli.py train -i data/ukb_sample.csv -t diabetes -m random_forest
```

```python
# Python API
from analysis.ml.models import MLPipeline

ml = MLPipeline(task='classification', test_size=0.2, cv_folds=5)
metrics = ml.train(df, target='diabetes',
                   features=['age', 'bmi', 'gender', 'smoking'],
                   model_name='logistic_regression')

print(f"AUC: {metrics.get('roc_auc')}, 准确率: {metrics['accuracy']}")
print(ml.get_feature_importance())

# 保存模型
ml.save('output/models/diabetes_model.joblib')
```

### 5.8 UKB 编码解码

```python
from connectors.ukb.decoder import UKBDecoder

decoder = UKBDecoder(coding_dir='data/dictionary/ukb')
decoder.add_coding('1001', {'0': 'No', '1': 'Yes'})
df['diabetes_label'] = decoder.decode_series(df['diabetes'], '1001')
```

### 5.9 跨数据集变量对齐

NHANES、UKB、CHARLS 的变量名各不相同。Harmonizer 将它们映射到统一的变量名：

```python
from connectors.harmonizer import Harmonizer

h = Harmonizer()

# 查看所有已定义的变量映射
print(h.variable_summary())

# 将各数据集对齐
nhanes_u = h.harmonize_nhanes(nhanes_df)
ukb_u = h.harmonize_ukb(ukb_df)
charls_u = h.harmonize_charls(charls_df)

# 查看三库共有变量
common = h.get_common_variables(['nhanes', 'ukb', 'charls'])
print(f"三库共有 {len(common)} 个变量: {common}")

# 添加自定义映射
h.add_mapping('my_var', nhanes_col='nhanes_col_name',
              ukb_col='ukb_col_name', charls_col='charls_col_name',
              description='自定义变量', var_type='continuous')
```

**已映射的核心变量**（19 个）：age, gender, race, education, income, bmi, height, weight, waist_circumference, systolic_bp, diastolic_bp, smoking_status, alcohol_status, diabetes, heart_attack, stroke, total_cholesterol, hdl_cholesterol, glucose

### 5.10 跨数据库联合分析

对多个 harmonize 后的数据集运行同一分析，用 meta 方法汇总结果：

```python
from analysis.cross_cohort import CrossCohortAnalysis

cca = CrossCohortAnalysis({
    "NHANES": df_nhanes,
    "UKB": df_ukb,
    "CHARLS": df_charls,
})

# Table 1 — 多库基线特征
t1 = cca.table_one(["age", "bmi", "diabetes", "smoking_status"])
print(t1)

# Meta 逻辑回归（固定效应 + 随机效应）
meta = cca.meta_logistic("diabetes", ["age", "bmi", "smoking_status"])
print(meta[["variable", "db", "or", "ci_lower", "ci_upper", "I2"]])

# Meta Cox 回归（跨库生存分析）
meta_cox = cca.meta_cox("survival_time", "death", ["age", "bmi"])

# 出版级森林图（Nature 期刊标准，PNG + SVG）
CrossCohortAnalysis.forest_plot(
    meta, title="Diabetes Risk Factors (3 Cohorts)",
    save_path="output/forest_diabetes.png",
)
```

**Meta 方法**: 逆方差加权（固定效应）+ DerSimonian-Laird（随机效应），含 Cochran's Q、I² 异质性统计量、τ² 估计。

### 5.11 GBD 疾病负担基准比对

将局部队列的患病率/发病率与 GBD 全球/区域估计进行比对：

```python
from connectors.gbd.loader import GBDLoader, BurdenBenchmark

# 加载 GBD CSV（从 https://vizhub.healthdata.org/gbd-results/ 下载）
gbd = GBDLoader("data/raw/gbd")
gbd.load("GBD_2021_Diabetes.csv")

# 基准比对
result = gbd.benchmark(
    local_val=0.125, cause="Diabetes mellitus",
    location="China", measure="Prevalence",
)
print(f"Local: {result['local']}, Global: {result['global']}, "
      f"Ratio: {result['ratio_vs_global']}×")

# 系统比对（自动计算局部队列患病率）
bb = BurdenBenchmark(gbd)
result = bb.compare_prevalence(df, disease_col="diabetes",
                               gbd_cause="Diabetes mellitus")
print(f"队列: {result['local']:.1%} | GBD: {result['location']}")
print(f"解读: {result['interpretation']}")  # 高于/低于/接近全球水平

# 疾病负担时间趋势图（Nature 期刊标准）
trend = gbd.trend(cause="Diabetes mellitus", measure="DALYs")
BurdenBenchmark.trend_plot(trend, save_path="output/gbd_trend.png")
```

> **注意**: GBD 没有公开 API，需从 [vizhub.healthdata.org/gbd-results](https://vizhub.healthdata.org/gbd-results/) 手动下载 CSV。

### 5.12 出版级图表标准

所有分析图表遵循 **Nature 期刊标准**：
- Arial / DejaVu Sans 字体
- 8pt 基准字号，9pt 标题，7pt 刻度标签
- 300 DPI 输出
- 双格式保存（PNG + SVG，SVG 可在 Illustrator 中编辑）
- 坐标轴仅保留左/下边框（top/right spines 移除）
- 使用 `plt.rc_context()` 上下文管理器，不污染全局 matplotlib 设置

---

## 6. 场景教程

### 场景 1：NHANES 糖尿病风险因素分析

```python
import pandas as pd
from core.config import Config
from connectors.nhanes.downloader import NHANESDownloader
from connectors.nhanes.parser import NHANESParser
from processing.cleaning import DataCleaner
from processing.imputation import Imputer
from analysis.descriptive import DescriptiveAnalysis
from analysis.association import AssociationAnalysis
from analysis.ml.models import MLPipeline
from reports.generator import ReportGenerator

cfg = Config.load()

# 1. 下载 + 解析
downloader = NHANESDownloader(data_dir=cfg.nhanes.data_dir, cache_dir=cfg.nhanes.cache_dir)
downloader.download_cycle('2017-2018', ['DEMO', 'DIQ', 'BMX', 'SMQ', 'ALQ'])
components = NHANESParser.parse_cycle(cfg.nhanes.data_dir)
df = NHANESParser.merge_components(components)

# 2. 清洗 + 插补
df = DataCleaner(missing_threshold=0.3).clean(df)
df = Imputer(numerical_strategy='median').fit_transform(df)

# 3. 关联分析
assoc = AssociationAnalysis()
for var in ['age', 'bmi', 'gender']:
    if var in df.columns:
        result = assoc.logistic_regression(df, 'diabetes', [var])
        print(f"{var}: OR={result['or'].values[0]:.2f}, p={result['p_value'].values[0]:.3f}")

# 4. ML 预测
ml = MLPipeline()
features = [c for c in df.columns if c not in ('diabetes', 'seqn')]
metrics = ml.train(df, 'diabetes', features[:5])
print(f"准确率: {metrics['accuracy']}, AUC: {metrics.get('roc_auc')}")

# 5. 报告
report = ReportGenerator(title='NHANES 糖尿病分析')
report.add_text(f'数据: NHANES 2017-2018, 样本量: {len(df)}')
report.add_table(DescriptiveAnalysis().summarize(df), title='变量统计')
report.generate_html()
```

### 场景 2：跨数据库糖尿病风险因素 Meta 分析

```python
from connectors.harmonizer import Harmonizer
from analysis.cross_cohort import CrossCohortAnalysis

# 假设已有三个队列的 harmonized 数据
h = Harmonizer()
nhanes = h.harmonize_nhanes(pd.read_parquet("data/nhanes.parquet"))
ukb = h.harmonize_ukb(pd.read_parquet("data/ukb.parquet"))
charls = h.harmonize_charls(pd.read_parquet("data/charls.dta"))

cca = CrossCohortAnalysis({"NHANES": nhanes, "UKB": ukb, "CHARLS": charls})

# Table 1
print(cca.table_one(["age", "bmi", "systolic_bp", "diabetes", "smoking_status"]))

# Meta 回归 + 森林图
meta = cca.meta_logistic("diabetes", ["age", "bmi", "smoking_status"])
CrossCohortAnalysis.forest_plot(meta, title="Diabetes — 3 Cohorts",
                                save_path="output/forest_diabetes.png")
```

### 场景 3：自动化批处理流水线

```python
from core.pipeline import Pipeline, PipelineStage

def load_clean(context):
    df = pd.read_csv('data/raw/ukb/ukb_sample.csv')
    from processing.cleaning import DataCleaner
    context['df'] = DataCleaner().clean(df)
    return {'rows': len(context['df'])}

def analyze(context):
    df = context['df']
    from analysis.descriptive import DescriptiveAnalysis
    DescriptiveAnalysis().summarize(df).to_csv('output/demographics.csv', index=False)
    return {}

def train_model(context):
    from analysis.ml.models import MLPipeline
    metrics = MLPipeline().train(context['df'], 'diabetes', ['age', 'bmi', 'gender', 'smoking'])
    return {'accuracy': metrics['accuracy']}

def generate_report(context):
    from reports.generator import ReportGenerator
    report = ReportGenerator(title='自动分析报告')
    report.add_metrics({'样本量': context.get('rows', 0),
                        '准确率': context.get('accuracy', 0)})
    return {'report': report.generate_html()}

pipeline = Pipeline(name='自动批处理')
pipeline.add_stages(
    PipelineStage('load', load_clean, description='加载清洗'),
    PipelineStage('analyze', analyze, depends_on=['load'], description='分析'),
    PipelineStage('train', train_model, depends_on=['load'], description='训练'),
    PipelineStage('report', generate_report, depends_on=['analyze', 'train'], description='报告'),
)
pipeline.run()
print(pipeline.summary())
```

---

## 7. 常见问题（FAQ）

### Q1：安装提示 "pip 不是内部或外部命令"

Python 未正确安装或未添加到 PATH。重新安装 Python 时**务必勾选** "Add Python to PATH"。

### Q2：激活环境提示 "source 不是内部或外部命令"

在 Windows CMD 中运行了 Bash 命令。解决方法：
- 使用 Git Bash（右键文件夹 → "Git Bash Here"）
- 或在 PowerShell 中执行：`.\venv\Scripts\Activate.ps1`

### Q3：下载 NHANES 数据失败

CDC 服务器在海外，可能不稳定。检查网络连接，必要时使用 VPN，或稍后重试。

### Q4：如何分析自己的数据？

将 CSV 放入 `data/` 目录，用 pandas 加载即可使用所有分析模块：
```python
df = pd.read_csv('data/my_data.csv')  # 中文数据加 encoding='gbk'
# 后续分析步骤与示例相同
```

### Q5：如何修改配置？

编辑项目根目录下的 `config.yaml`，可修改：数据路径、NHANES 周期、清洗参数、ML 参数等。

### Q6：需要安装 R 吗？

**不需要**。R 集成是可选的，平台提供纯 Python 版本的 Kaplan-Meier 估计和 Cox 回归（基于 lifelines）。

### Q7：数据都存放在哪里？

| 数据类型 | 存放位置 |
|---------|---------|
| NHANES 原始文件 (.xpt) | `data/raw/nhanes/` |
| UKB 数据 (.csv/.tab) | `data/raw/ukb/` |
| CHARLS 数据 (.dta) | `data/raw/charls/` |
| GBD 数据 (.csv) | `data/raw/gbd/` |
| 清洗后数据 (.parquet) | `data/processed/` |
| SQLite 数据库 | `data/ukb_nhanes.db` |
| 缓存 | `data/cache/` |
| 报告 | `output/` |

### Q8：内存不够怎么办？

```python
# 只加载需要的列
df = pd.read_parquet('data/file.parquet', columns=['age', 'bmi', 'diabetes'])
```
或在 `config.yaml` 中提高 `missing_threshold` 以删除更多列。

### Q9：如何完全卸载？

删除项目文件夹即可：`rm -rf /path/to/ukb-nhanes-platform`

---

## 8. 项目结构说明

```
ukb-nhanes-platform/
│
├── cli.py                         # 命令行入口
├── config.yaml                    # 全局配置文件
├── requirements.txt               # Python 依赖
├── install.sh                     # 一键安装脚本
├── run_joint_analysis.py          # 联合分析端到端演示
├── generate_publication_figures.py # Nature 期刊标准图表模板
│
├── core/                          # 核心基础设施
│   ├── config.py                  # 配置加载（类型安全 dataclass）
│   ├── database.py                # SQLite 数据持久化
│   ├── cache.py                   # 数据缓存
│   └── pipeline.py                # DAG 流水线编排器
│
├── connectors/                    # 数据接入层
│   ├── harmonizer.py              # 跨数据集变量对齐（19 变量 × 3 库）
│   ├── nhanes/
│   │   ├── downloader.py          # CDC 官网自动下载
│   │   └── parser.py              # XPT → Parquet 解析
│   ├── ukb/
│   │   ├── loader.py              # UKB 数据加载 + 模拟数据生成
│   │   └── decoder.py             # UKB 编码值解码
│   ├── charls/
│   │   └── loader.py              # CHARLS DTA 加载 + 模拟数据生成
│   └── gbd/
│       └── loader.py              # GBD 疾病负担加载 + 基准比对
│
├── processing/                    # 数据处理
│   ├── cleaning.py                # 缺失值、异常值、重复数据清洗
│   ├── imputation.py              # 缺失值插补（中位数/众数/MICE）
│   └── feature_engineering.py     # 衍生变量 + 标准化
│
├── analysis/                      # 分析模块
│   ├── descriptive.py             # 描述性统计
│   ├── association.py             # 关联分析（相关、逻辑回归、线性回归）
│   ├── survival.py                # 生存分析（KM + Cox）
│   ├── cross_cohort.py            # 跨库 Meta 分析 + 森林图（Nature 标准）
│   └── ml/
│       ├── models.py              # ML 模型训练 + 持久化
│       └── evaluation.py          # 模型评估
│
├── viz/                           # 可视化
│   └── static_plots.py            # 静态图表（分布图、热力图等）
│
├── r_bridge/                      # R 语言集成（可选）
│   └── runner.py                  # rpy2 桥接器
│
├── reports/                       # 报告生成
│   └── generator.py               # HTML 分析报告
│
├── tests/                         # 测试（91 个用例）
│   ├── test_config.py             ├── test_database.py
│   ├── test_cache.py              ├── test_pipeline.py
│   ├── test_cleaning.py           ├── test_imputation.py
│   ├── test_feature_engineering.py ├── test_descriptive.py
│   ├── test_association.py        ├── test_cross_cohort.py
│   └── test_gbd_loader.py
│
├── data/                          # 数据目录（自动创建）
├── output/                        # 输出目录
├── projects/                      # 项目文件夹（PROJ_0001, ...）
├── notebooks/                     # Jupyter 笔记本
└── venv/                          # Python 虚拟环境
```

---

## 9. 命令速查表

```bash
# 激活环境
cd /path/to/ukb-nhanes-platform
source venv/Scripts/activate

# 查看平台信息
python cli.py info

# 项目管理
python cli.py new-project --title "糖尿病跨库分析"
python cli.py list-projects

# 下载数据
python cli.py download-nhanes --cycle 2017-2018
python cli.py parse-nhanes --cycle 2017-2018

# 创建模拟数据
python cli.py create-sample-ukb --n-rows 1000
python cli.py create-sample-charls --n-rows 500

# 变量对齐
python cli.py harmonize -i data/nhanes.parquet -d nhanes
python cli.py harmonize -i data/charls.dta -d charls

# 数据清洗
python cli.py clean -i data/harmonized.parquet

# 分析
python cli.py report -i data/cleaned.parquet
python cli.py train -i data/cleaned.parquet -t diabetes -m random_forest

# 跨库 Meta 分析
python cli.py cross-cohort \
  -i data/nhanes_h.parquet=NHANES \
  -i data/ukb_h.parquet=UKB \
  -i data/charls_h.parquet=CHARLS \
  -t diabetes -p age,bmi,smoking_status

# GBD 基准比对
python cli.py gbd-benchmark -i data/gbd.csv \
  --cause "Diabetes mellitus" --local-val 0.125

# 端到端演示
python run_joint_analysis.py

# 退出
deactivate
```

### 参考资料

- [ukbflow](https://github.com/evanbio/ukbflow) — UKB RAP 工作流设计
- [LUKB](https://github.com/HaiGenBuShang/LUKB) — 本地 UKB 数据预处理
- [nhanesA](https://github.com/cjendres1/nhanes) — NHANES R 包
- [IMPACT](https://github.com/suinleelab/IMPACT) — UKB+NHANES 联合分析
- [CHARLS](https://charls.pku.edu.cn/) — 中国健康与养老追踪调查
- [GBD](https://vizhub.healthdata.org/gbd-results/) — IHME 全球疾病负担

### 关于

本平台专为流行病学多数据库联合挖掘设计。如有问题或建议，欢迎提交 GitHub Issue。
