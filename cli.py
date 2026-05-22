"""命令行入口 - ukb-nhanes CLI

提供从数据下载到报告生成的一站式命令行工具。
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click

from core.config import Config
from core.pipeline import Pipeline, PipelineStage

logger = logging.getLogger(__name__)


@click.group()
@click.option("--config", "-c", default="config.yaml", help="配置文件路径")
@click.option("--project-id", "-p", default=None, help="项目编号（如 PROJ_0001），指定后所有路径重定向到 projects/ 下")
@click.option("--title", default="", help="项目标题（新建项目时使用）")
@click.option("--verbose", "-v", is_flag=True, help="详细日志")
@click.pass_context
def cli(ctx, config, project_id, title, verbose):
    """UK Biobank / NHANES 数据挖掘平台"""
    ctx.ensure_object(dict)

    log_level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    cfg = Config.load(config)

    if project_id:
        cfg.project.project_id = project_id
        proj_root = cfg.scaffold_project(title=title)
        click.echo(f"项目目录: {proj_root}")
    else:
        cfg.ensure_dirs()

    ctx.obj["config"] = cfg


@cli.command()
@click.option("--cycle", default="2017-2018", help="NHANES 周期")
@click.option("--components", "-c", multiple=True, help="组件名（可多次指定）")
@click.option("--force", is_flag=True, help="强制重新下载")
@click.pass_context
def download_nhanes(ctx, cycle, components, force):
    """下载 NHANES 数据"""
    from connectors.nhanes.downloader import NHANESDownloader

    cfg = ctx.obj["config"]
    downloader = NHANESDownloader(
        base_url=cfg.nhanes.cdc_base_url,
        data_dir=cfg.nhanes.data_dir,
        cache_dir=cfg.nhanes.cache_dir,
    )

    comp_list = list(components) if components else None
    results = downloader.download_cycle(cycle, comp_list, force=force)

    click.echo(f"下载完成: {len(results)} 个文件")
    for comp, path in results.items():
        size_kb = path.stat().st_size / 1024
        click.echo(f"  {comp}: {path.name} ({size_kb:.1f} KB)")


@cli.command()
@click.option("--cycle", default="2017-2018", help="NHANES 周期")
@click.option("--output", "-o", default=None, help="输出 Parquet 路径")
@click.pass_context
def parse_nhanes(ctx, cycle, output):
    """解析 NHANES XPT 文件为 Parquet"""
    from connectors.nhanes.parser import NHANESParser

    cfg = ctx.obj["config"]
    cycle_dir = Path(cfg.nhanes.data_dir)

    if output is None:
        output = str(Path(cfg.project.data_dir) / f"nhanes_{cycle.replace('-', '_')}.parquet")

    components = NHANESParser.parse_cycle(cycle_dir)
    merged = NHANESParser.merge_components(components)
    NHANESParser.save_as_parquet(merged, output)

    click.echo(f"解析完成:")
    click.echo(f"  组件: {list(components.keys())}")
    click.echo(f"  行数: {len(merged)}")
    click.echo(f"  列数: {len(merged.columns)}")
    click.echo(f"  输出: {output}")


@cli.command()
@click.option("--n-rows", default=100, help="模拟数据行数")
@click.option("--output", "-o", default=None, help="输出 CSV 路径")
@click.pass_context
def create_sample_ukb(ctx, n_rows, output):
    """创建 UKB 模拟数据用于测试"""
    from connectors.ukb.loader import UKBLoader

    cfg = ctx.obj["config"]
    if output is None:
        output = str(Path(cfg.ukb.data_dir) / "ukb_sample.csv")

    UKBLoader.save_sample_data(output, n_rows=n_rows)
    click.echo(f"模拟 UKB 数据已创建: {output}")


@cli.command()
@click.option("--n-rows", default=200, help="模拟数据行数")
@click.option("--output", "-o", default=None, help="输出 CSV 路径")
@click.pass_context
def create_sample_charls(ctx, n_rows, output):
    """创建 CHARLS 模拟数据用于测试"""
    from connectors.charls.loader import CHARLSLoader

    cfg = ctx.obj["config"]
    if output is None:
        output = str(Path(cfg.charls.data_dir) / "charls_sample.csv")

    CHARLSLoader.save_sample_data(output, n_rows=n_rows)
    click.echo(f"模拟 CHARLS 数据已创建: {output}")


@cli.command()
@click.option("--input", "-i", required=True, help="输入数据路径 (CSV/DTA)")
@click.option("--dataset", "-d", default="charls", help="数据集标识 (charls)")
@click.option("--output", "-o", default=None, help="输出对齐后数据路径")
@click.option("--keep-unmapped", is_flag=True, help="保留未映射的列")
@click.pass_context
def harmonize(ctx, input, dataset, output, keep_unmapped):
    """将数据集映射到统一变量名"""
    import pandas as pd
    from connectors.harmonizer import Harmonizer

    cfg = ctx.obj["config"]

    if input.endswith(".parquet"):
        df = pd.read_parquet(input)
    elif input.endswith(".dta"):
        df = pd.read_stata(input)
    else:
        df = pd.read_csv(input)

    harmonizer = Harmonizer()
    if dataset == "nhanes":
        result = harmonizer.harmonize_nhanes(df, keep_unmapped=keep_unmapped)
    elif dataset == "ukb":
        result = harmonizer.harmonize_ukb(df, keep_unmapped=keep_unmapped)
    elif dataset == "charls":
        result = harmonizer.harmonize_charls(df, keep_unmapped=keep_unmapped)
    else:
        raise click.BadParameter(f"不支持的数据集: {dataset}。支持: nhanes, ukb, charls")

    if output is None:
        output = str(Path(cfg.project.data_dir) / f"{dataset}_harmonized.parquet")
    result.to_parquet(output, index=False)

    click.echo(f"变量对齐完成 ({dataset.upper()}):")
    click.echo(f"  映射变量: {len(result.columns)}")
    click.echo(f"  样本数:   {len(result)}")
    click.echo(f"  输出:     {output}")


@cli.command()
@click.option("--input", "-i", required=True, help="输入数据路径 (Parquet)")
@click.option("--output", "-o", default=None, help="输出清洗后数据路径")
@click.pass_context
def clean(ctx, input, output):
    """数据清洗"""
    import pandas as pd
    from processing.cleaning import DataCleaner

    cfg = ctx.obj["config"]
    df = pd.read_parquet(input)

    cleaner = DataCleaner(
        drop_duplicates=cfg.processing.cleaning.drop_duplicates,
        handle_missing=cfg.processing.cleaning.handle_missing,
        missing_threshold=cfg.processing.cleaning.missing_threshold,
        outlier_method=cfg.processing.cleaning.outlier_method,
        outlier_threshold=cfg.processing.cleaning.outlier_threshold,
    )
    cleaned = cleaner.clean(df)
    report = cleaner.get_cleaning_report()

    if output is None:
        output = str(Path(cfg.project.data_dir) / "cleaned.parquet")
    cleaned.to_parquet(output, index=False)

    click.echo(f"清洗完成:")
    click.echo(f"  原始行数: {len(df)}")
    click.echo(f"  清洗后: {len(cleaned)}")
    if not report.empty:
        click.echo(f"  清洗步骤:")
        click.echo(report.to_string())
    click.echo(f"  输出: {output}")


@cli.command()
@click.option("--input", "-i", required=True, help="输入数据路径")
@click.option("--output", "-o", default=None, help="报告输出路径")
@click.pass_context
def report(ctx, input, output):
    """生成数据分析报告"""
    import pandas as pd
    from analysis.descriptive import DescriptiveAnalysis
    from reports.generator import ReportGenerator

    cfg = ctx.obj["config"]

    # 加载数据
    if input.endswith(".parquet"):
        df = pd.read_parquet(input)
    else:
        df = pd.read_csv(input)

    # 生成描述性统计
    desc = DescriptiveAnalysis()
    summary = desc.summarize(df)

    # 生成报告
    report = ReportGenerator(
        title=f"数据分析报告 - {Path(input).stem}",
        output_dir=cfg.project.output_dir,
    )
    report.add_text(
        f"数据集: {Path(input).name}\n"
        f"样本量: {len(df)} 行, {len(df.columns)} 列\n"
        f"分析时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}"
    )
    report.add_table(summary, title="描述性统计汇总")
    report.add_metrics({
        "样本量": len(df),
        "变量数": len(df.columns),
        "缺失率": f"{df.isna().mean().mean() * 100:.1f}%",
        "数值变量": len(df.select_dtypes("number").columns),
        "分类变量": len(df.select_dtypes(exclude="number").columns),
    }, title="数据集概览")

    output_path = report.generate_html(output)
    click.echo(f"报告已生成: {output_path}")


@cli.command()
@click.option("--input", "-i", required=True, help="输入数据路径")
@click.option("--target", "-t", required=True, help="目标变量")
@click.option("--model", "-m", default="logistic_regression", help="模型名称")
@click.option("--output", "-o", default=None, help="模型输出路径（.joblib）")
@click.pass_context
def train(ctx, input, target, model, output):
    """训练机器学习模型并保存"""
    import pandas as pd
    from analysis.ml.models import MLPipeline

    cfg = ctx.obj["config"]
    df = pd.read_parquet(input) if input.endswith(".parquet") else pd.read_csv(input)

    features = [c for c in df.columns if c != target]

    pipeline = MLPipeline(
        task="classification" if df[target].nunique() <= 10 else "regression",
    )
    metrics = pipeline.train(df, target, features, model_name=model)

    click.echo(f"模型训练完成: {model}")
    for key, value in metrics.items():
        if key not in ("features",):
            click.echo(f"  {key}: {value}")

    if output is None:
        output = str(Path(cfg.project.output_dir) / "models" / f"{model}.joblib")
    saved_path = pipeline.save(output)
    click.echo(f"模型已保存: {saved_path}")


@cli.command()
@click.option("--inputs", "-i", multiple=True, required=True, help="输入数据路径 (HARMONIZED_CSV=NAME)，可多次指定")
@click.option("--outcome", "-t", required=True, help="结局变量")
@click.option("--predictors", "-p", default="age,bmi,smoking_status", help="预测变量（逗号分隔）")
@click.option("--output", "-o", default=None, help="输出 CSV 路径")
@click.pass_context
def cross_cohort(ctx, inputs, outcome, predictors, output):
    """跨数据库 meta 分析（逻辑回归 + 森林图）"""
    import pandas as pd
    from analysis.cross_cohort import CrossCohortAnalysis

    cfg = ctx.obj["config"]
    datasets = {}
    for entry in inputs:
        path, _, name = entry.partition("=")
        df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
        datasets[name] = df

    pred_list = [p.strip() for p in predictors.split(",")]
    cca = CrossCohortAnalysis(datasets)

    click.echo(f"跨数据库 Meta 分析:")
    click.echo(f"  数据集: {list(datasets.keys())}")
    click.echo(f"  结局: {outcome} ~ {' + '.join(pred_list)}")

    meta = cca.meta_logistic(outcome, pred_list)
    if output is None:
        output = str(Path(cfg.project.output_dir) / "meta_results.csv")
    meta.to_csv(output, index=False)
    click.echo(f"  结果已保存: {output}")

    # 森林图
    fig_path = str(Path(output).with_suffix(".png"))
    CrossCohortAnalysis.forest_plot(meta, title=f"Meta: {outcome}", save_path=fig_path)
    click.echo(f"  森林图: {fig_path} (+ .svg)")


@cli.command()
@click.option("--input", "-i", required=True, help="GBD CSV 文件路径")
@click.option("--cause", required=True, help="GBD 病因名（如 'Diabetes mellitus'）")
@click.option("--local-val", type=float, default=None, help="本地患病率（小数）")
@click.option("--location", default="China", help="目标地区")
@click.option("--measure", default="Prevalence", help="测量指标")
@click.option("--output", "-o", default=None, help="输出 CSV 路径")
@click.pass_context
def gbd_benchmark(ctx, input, cause, local_val, location, measure, output):
    """GBD 疾病负担基准比对"""
    from connectors.gbd.loader import GBDLoader, BurdenBenchmark

    cfg = ctx.obj["config"]
    loader = GBDLoader(data_dir=cfg.gbd.data_dir)
    df = loader.load(input)

    if local_val is not None:
        result = loader.benchmark(local_val, cause=cause, location=location, measure=measure)
        click.echo(f"GBD 基准比对:")
        for k, v in result.items():
            click.echo(f"  {k}: {v}")
    else:
        click.echo(f"GBD 数据已加载: {len(df)} 行")

    # 趋势图
    trend = loader.trend(cause=cause, location=location, measure="DALYs")
    if output is None:
        output = str(Path(cfg.project.output_dir) / "gbd_trend.png")
    BurdenBenchmark.trend_plot(trend, title=f"{cause} — DALY Trend", save_path=output)
    click.echo(f"  趋势图: {output} (+ .svg)")


@cli.command()
@click.option("--title", default="", help="项目标题")
@click.option("--description", default="", help="项目描述")
@click.pass_context
def new_project(ctx, title, description):
    """创建新项目文件夹"""
    cfg = ctx.obj["config"]
    cfg.project.project_id = ""  # 强制自动分配
    proj_root = cfg.scaffold_project(title=title, description=description)
    click.echo(f"项目已创建: {cfg.project.project_id}")
    click.echo(f"路径: {proj_root}")
    click.echo(f"子目录: raw/  processed/  output/figures/  output/reports/  output/models/")


@cli.command()
@click.pass_context
def list_projects(ctx):
    """列出所有项目"""
    cfg = ctx.obj["config"]
    projects = Config.list_projects(cfg.project.projects_dir)
    if not projects:
        click.echo("暂无项目。使用 'new-project' 创建第一个项目。")
        return
    click.echo(f"{'ID':<14} {'Title':<40} {'Created':<22}")
    click.echo("-" * 76)
    for p in projects:
        title = p.get("title", "")[:38]
        created = p.get("created_at", "")[:20]
        click.echo(f"{p['id']:<14} {title:<40} {created:<22}")


@cli.command()
@click.pass_context
def info(ctx):
    """显示平台信息"""
    cfg = ctx.obj["config"]
    click.echo(f"=== UK Biobank / NHANES 数据挖掘平台 ===")
    click.echo(f"项目编号: {cfg.project.project_id or '(未设置)'}")
    click.echo(f"项目目录: {cfg.project.projects_dir}")
    click.echo(f"数据目录: {cfg.project.data_dir}")
    click.echo(f"输出目录: {cfg.project.output_dir}")
    click.echo(f"数据库:   {cfg.database.path}")
    click.echo(f"")
    click.echo(f"NHANES 数据目录: {cfg.nhanes.data_dir}")
    click.echo(f"NHANES 周期:     {', '.join(cfg.nhanes.cycles)}")
    click.echo(f"")
    click.echo(f"UKB 数据目录:    {cfg.ukb.data_dir}")
    click.echo(f"")
    click.echo(f"CHARLS 数据目录:  {cfg.charls.data_dir}")
    click.echo(f"CHARLS 波次:      {', '.join(cfg.charls.waves)}")
    click.echo(f"")
    click.echo(f"GBD 数据目录:     {cfg.gbd.data_dir}")
    click.echo(f"")
    click.echo(f"可用命令:")
    click.echo(f"  new_project       创建新项目文件夹")
    click.echo(f"  list_projects     列出所有项目")
    click.echo(f"  download-nhanes   下载 NHANES 数据")
    click.echo(f"  parse-nhanes      解析 NHANES XPT 文件")
    click.echo(f"  create-sample-ukb    创建 UKB 模拟数据")
    click.echo(f"  create-sample-charls 创建 CHARLS 模拟数据")
    click.echo(f"  harmonize           跨数据集变量对齐")
    click.echo(f"  clean                数据清洗")
    click.echo(f"  cross-cohort        跨数据库 Meta 分析")
    click.echo(f"  gbd-benchmark       GBD 疾病负担基准比对")
    click.echo(f"  report            生成分析报告")
    click.echo(f"  train             训练 ML 模型")
    click.echo(f"")
    click.echo(f"提示: 使用 -p PROJ_XXXX 将任何命令的输出重定向到项目文件夹")


if __name__ == "__main__":
    cli()
