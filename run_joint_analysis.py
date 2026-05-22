"""联合数据库挖掘 — 端到端演示脚本

使用模拟数据（NHANES / UKB / CHARLS）跑通完整的跨库分析流程：
  1. 数据生成 → 2. 变量对齐 → 3. 联合分析 → 4. GBD 基准比对 → 5. 输出图表
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.cross_cohort import CrossCohortAnalysis
from analysis.descriptive import DescriptiveAnalysis
from connectors.gbd.loader import GBDLoader, BurdenBenchmark
from connectors.harmonizer import Harmonizer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

OUTPUT = Path("output/joint_analysis")
OUTPUT.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Step 1: 生成模拟数据（3 个队列，各有不同的人口学特征）
# =============================================================================
def generate_cohort_data():
    """生成 NHANES / UKB / CHARLS 风格模拟数据"""
    np.random.seed(2024)

    configs = {
        "NHANES": {
            "age_mean": 48, "age_std": 18, "bmi_mean": 29.2, "bmi_std": 6.8,
            "dm_prev": 0.14, "htn_prev": 0.35, "smoke_rate": 0.22,
        },
        "UKB": {
            "age_mean": 57, "age_std": 8, "bmi_mean": 27.4, "bmi_std": 4.8,
            "dm_prev": 0.09, "htn_prev": 0.28, "smoke_rate": 0.10,
        },
        "CHARLS": {
            "age_mean": 62, "age_std": 10, "bmi_mean": 24.1, "bmi_std": 5.2,
            "dm_prev": 0.16, "htn_prev": 0.42, "smoke_rate": 0.35,
        },
    }

    datasets = {}
    for cohort, cfg in configs.items():
        n = 500
        age = np.random.normal(cfg["age_mean"], cfg["age_std"], n).clip(18, 90)
        bmi = np.random.normal(cfg["bmi_mean"], cfg["bmi_std"], n).clip(15, 50)
        gender = np.random.binomial(1, 0.48, n)
        smoking = np.random.binomial(1, cfg["smoke_rate"], n)
        sbp = np.random.normal(125 + 0.5 * (age - 50) + 2 * smoking, 15, n).clip(80, 200)
        dbp = np.random.normal(78 + 0.3 * (age - 50) + 1.5 * smoking, 10, n).clip(50, 120)

        # 糖尿病：年龄+BMI+吸烟 → 逻辑模型
        logit_dm = (
            np.log(cfg["dm_prev"] / (1 - cfg["dm_prev"]))
            + 0.04 * (age - 50) + 0.08 * (bmi - 25) + 0.5 * smoking
        )
        diabetes = (np.random.random(n) < 1 / (1 + np.exp(-logit_dm))).astype(int)

        # 高血压：年龄+BMI+吸烟
        logit_htn = (
            np.log(cfg["htn_prev"] / (1 - cfg["htn_prev"]))
            + 0.06 * (age - 50) + 0.05 * (bmi - 25) + 0.4 * smoking
        )
        hypertension = (np.random.random(n) < 1 / (1 + np.exp(-logit_htn))).astype(int)

        # 生存时间（模拟随访）
        baseline_hazard = 0.01 + 0.0005 * (age - 50) + 0.001 * bmi
        surv_time = np.random.exponential(1 / baseline_hazard, n).clip(1, 180)

        datasets[cohort] = pd.DataFrame({
            "age": np.round(age, 1),
            "gender": gender,
            "bmi": np.round(bmi, 1),
            "smoking_status": smoking,
            "systolic_bp": np.round(sbp, 1),
            "diastolic_bp": np.round(dbp, 1),
            "diabetes": diabetes,
            "hypertension": hypertension,
            "survival_time": np.round(surv_time, 1),
        })

        logger.info(
            f"{cohort}: n={n}, age={age.mean():.0f}±{age.std():.0f}, "
            f"BMI={bmi.mean():.1f}±{bmi.std():.1f}, "
            f"DM={diabetes.mean():.1%}, HTN={hypertension.mean():.1%}"
        )

    return datasets


# =============================================================================
# Step 2: 变量对齐（用原始列名模拟 NHANES 命名风格）
# =============================================================================
def harmonize_datasets(datasets):
    """Harmonize: 已是统一列名，直接通过。实际使用时要先调 Harmonizer。"""
    # 演示 Harmonizer 用法：从 nhanes/ukb/charls 原始列名映射到统一变量名
    h = Harmonizer()

    # 给 NHANES 和 CHARLS 模拟原始列名
    nhanes_raw = datasets["NHANES"].rename(columns={
        "age": "ridageyr", "gender": "riagendr", "bmi": "bmxbmi",
        "smoking_status": "smq020", "systolic_bp": "bpxsy1",
        "diastolic_bp": "bpxdi1", "diabetes": "diq010",
    })

    ukb_raw = datasets["UKB"].rename(columns={
        "age": "age", "gender": "sex", "bmi": "bmi",
        "smoking_status": "smoking_status", "systolic_bp": "systolic_bp",
        "diastolic_bp": "diastolic_bp", "diabetes": "diabetes",
    })

    charls_raw = datasets["CHARLS"].rename(columns={
        "age": "age", "gender": "ba002", "bmi": "da004",
        "smoking_status": "da051", "systolic_bp": "da034",
        "diastolic_bp": "da035", "diabetes": "da008_1",
        "hypertension": "mh_htn",
    })

    # 添加 hypertension 到变量映射（不在默认 VARIABLE_MAP 中）
    h.add_mapping("hypertension",
        nhanes_col="hypertension", ukb_col="hypertension", charls_col="mh_htn",
        description="高血压诊断", var_type="categorical",
    )

    # keep_unmapped=False：只保留已映射的列（更接近实际使用场景）
    nhanes_h = h.harmonize_nhanes(nhanes_raw, keep_unmapped=False)
    ukb_h = h.harmonize_ukb(ukb_raw, keep_unmapped=False)
    charls_h = h.harmonize_charls(charls_raw, keep_unmapped=False)

    # 找出三库共有变量
    common = h.get_common_variables(["nhanes", "ukb", "charls"])
    logger.info(f"三库共有变量 ({len(common)}): {common}")

    return {"NHANES": nhanes_h, "UKB": ukb_h, "CHARLS": charls_h}, h


# =============================================================================
# Step 3: 联合分析
# =============================================================================
def run_joint_analysis(datasets):
    """跑联合分析全流程：Table 1 → Meta 回归 → 森林图"""
    cca = CrossCohortAnalysis(datasets)

    # 3.1 Table 1 — 多库基线特征
    logger.info("=== Table 1: 多库基线特征 ===")
    vars_to_report = ["age", "gender", "bmi", "smoking_status", "systolic_bp", "diabetes"]
    t1 = cca.table_one(vars_to_report)
    print("\n" + t1.to_string(index=False))
    t1.to_csv(OUTPUT / "table_one.csv", index=False)

    # 3.2 Meta 逻辑回归 — 糖尿病风险因素
    logger.info("\n=== Meta 逻辑回归: Diabetes ===")
    meta_dm = cca.meta_logistic("diabetes", ["age", "bmi", "smoking_status"])
    # 只显示核心结果
    result_cols = ["variable", "db", "or", "ci_lower", "ci_upper", "p_value", "I2"]
    dm_display = meta_dm[result_cols].copy()
    print("\n" + dm_display.to_string(index=False))
    meta_dm.to_csv(OUTPUT / "meta_diabetes.csv", index=False)

    # 3.3 Meta 逻辑回归 — 高血压风险因素
    logger.info("\n=== Meta 逻辑回归: Hypertension ===")
    meta_htn = cca.meta_logistic("hypertension", ["age", "bmi", "smoking_status"])
    print("\n" + meta_htn[result_cols].to_string(index=False))
    meta_htn.to_csv(OUTPUT / "meta_hypertension.csv", index=False)

    # 3.4 森林图
    logger.info("\n=== 生成森林图 ===")
    fig_dm = CrossCohortAnalysis.forest_plot(
        meta_dm,
        title="Risk Factors for Diabetes (3 Cohorts)",
        save_path=str(OUTPUT / "forest_diabetes.png"),
    )
    logger.info(f"  → {OUTPUT / 'forest_diabetes.png'}")

    fig_htn = CrossCohortAnalysis.forest_plot(
        meta_htn,
        title="Risk Factors for Hypertension (3 Cohorts)",
        save_path=str(OUTPUT / "forest_hypertension.png"),
    )
    logger.info(f"  → {OUTPUT / 'forest_hypertension.png'}")

    import matplotlib.pyplot as plt
    plt.close("all")

    return cca, meta_dm, meta_htn


# =============================================================================
# Step 4: GBD 疾病负担基准比对
# =============================================================================
def run_gbd_benchmark(datasets):
    """模拟 GBD 数据 + 本地患病率比对"""

    # 4.1 生成模拟 GBD 参考数据
    gbd_csv = OUTPUT / "simulated_gbd.csv"
    gbd_data = pd.DataFrame({
        "measure_name": ["Prevalence"] * 6 + ["DALYs"] * 4,
        "location_name": [
            "Global", "China", "United States", "United Kingdom",
            "East Asia", "Global",
        ] + ["Global", "China", "Global", "China"],
        "sex_name": "Both",
        "age_name": "All ages",
        "cause_name": [
            "Diabetes mellitus", "Diabetes mellitus", "Diabetes mellitus",
            "Diabetes mellitus", "Diabetes mellitus",
            "Hypertensive heart disease",
        ] + ["Diabetes mellitus"] * 4,
        "rei_name": "",
        "metric_name": ["Rate"] * 6 + ["Rate"] * 4,
        "year": [2021] * 6 + [2019, 2019, 2021, 2021],
        "val": [
            0.083, 0.109, 0.115, 0.072, 0.102, 0.062,  # prevalence rates
            680, 790, 720, 810,  # DALY rates
        ],
        "upper": [
            0.089, 0.118, 0.124, 0.078, 0.110, 0.068,
            740, 850, 780, 870,
        ],
        "lower": [
            0.077, 0.100, 0.106, 0.066, 0.094, 0.056,
            620, 730, 660, 750,
        ],
    })
    gbd_data.to_csv(gbd_csv, index=False)
    logger.info(f"\n模拟 GBD 数据: {gbd_csv} ({len(gbd_data)} 行)")

    # 4.2 GBD 加载 + 基准比对
    loader = GBDLoader(data_dir=str(OUTPUT.absolute()))
    loader.load(str(gbd_csv.absolute()))

    # 糖尿病 — 中国
    dm_cn = loader.benchmark(
        local_val=datasets["CHARLS"]["diabetes"].mean(),
        cause="Diabetes mellitus", location="China", measure="Prevalence",
    )
    # 糖尿病 — 美国
    dm_us = loader.benchmark(
        local_val=datasets["NHANES"]["diabetes"].mean(),
        cause="Diabetes mellitus", location="United States", measure="Prevalence",
    )
    # 糖尿病 — 英国
    dm_uk = loader.benchmark(
        local_val=datasets["UKB"]["diabetes"].mean(),
        cause="Diabetes mellitus", location="United Kingdom", measure="Prevalence",
    )

    logger.info("\n=== GBD 疾病负担基准比对 ===")
    for label, result in [("CHARLS vs China", dm_cn), ("NHANES vs US", dm_us), ("UKB vs UK", dm_uk)]:
        print(f"\n{label}:")
        for k, v in result.items():
            print(f"  {k}: {v}")

    # 4.3 用 BurdenBenchmark 做正式比对
    bb = BurdenBenchmark(loader)
    for cohort, location in [("NHANES", "United States"), ("UKB", "United Kingdom"), ("CHARLS", "China")]:
        df = datasets[cohort]
        result = bb.compare_prevalence(
            df, disease_col="diabetes",
            gbd_cause="Diabetes mellitus", gbd_location=location,
        )
        print(f"\n{cohort} 队列患病率 vs GBD {location}:")
        print(f"  队列: {result['local']:.1%}  |  GBD: {result['location']}")
        print(f"  比值: {result['ratio_vs_global']}×  |  {result['interpretation']}")

    # 4.4 趋势图
    trend = loader.trend(cause="Diabetes mellitus", measure="DALYs")
    BurdenBenchmark.trend_plot(
        trend,
        local_points=[
            {"year": 2021, "val": 720, "label": "GBD Global"},
        ],
        title="Diabetes Mellitus — DALY Rate Trend",
        save_path=str(OUTPUT / "gbd_trend.png"),
    )
    logger.info(f"  → {OUTPUT / 'gbd_trend.png'}")

    import matplotlib.pyplot as plt
    plt.close("all")

    return loader


# =============================================================================
# Step 5: 输出汇总
# =============================================================================
def main():
    logger.info("=" * 60)
    logger.info("  联合数据库挖掘 — 端到端演示")
    logger.info("=" * 60)

    datasets = generate_cohort_data()
    harmonized, harmonizer = harmonize_datasets(datasets)
    cca, meta_dm, meta_htn = run_joint_analysis(harmonized)
    gbd_loader = run_gbd_benchmark(datasets)

    # 变量映射汇总
    varmap = harmonizer.variable_summary()
    varmap.to_csv(OUTPUT / "variable_mapping.csv", index=False)

    logger.info(f"\n{'='*60}")
    logger.info(f"  全部输出文件: {OUTPUT.absolute()}")
    for f in sorted(OUTPUT.glob("*")):
        if f.is_file():
            size_kb = f.stat().st_size / 1024
            logger.info(f"    {f.name} ({size_kb:.1f} KB)")
    logger.info(f"{'='*60}")
    logger.info("  联合分析流程完成。")


if __name__ == "__main__":
    main()
