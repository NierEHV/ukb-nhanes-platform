# NHANES 调查权重分析
# 处理 NHANES 复杂抽样设计

if (!require("survey", quietly=TRUE)) install.packages("survey")
library(survey)

# 设置 NHANES 调查设计
setup_nhanes_design <- function(data, psu="sdmvpsu", strata="sdmvstra",
                                 wt="wtmec2yr") {
  # NHANES 使用 2 年 MEC 权重 (wtmec2yr)
  # 对于多周期合并，需要调整权重
  design <- svydesign(
    id = as.formula(paste0("~", psu)),
    strata = as.formula(paste0("~", strata)),
    weights = as.formula(paste0("~", wt)),
    data = data,
    nest = TRUE
  )
  return(design)
}

# 加权描述性统计
weighted_summary <- function(design, variable, by_var=NULL) {
  if (is.null(by_var)) {
    # 总体均值/比例
    if (is.numeric(design$variables[[variable]])) {
      result <- svymean(as.formula(paste0("~", variable)), design, na.rm=TRUE)
    } else {
      result <- svytable(as.formula(paste0("~", variable)), design)
      result <- prop.table(result)
    }
  } else {
    # 分组统计
    formula <- as.formula(paste0("~", variable))
    by_formula <- as.formula(paste0("~", by_var))

    if (is.numeric(design$variables[[variable]])) {
      result <- svyby(formula, by_formula, design, svymean, na.rm=TRUE)
    } else {
      result <- svytable(as.formula(paste0("~", variable, " + ", by_var)), design)
      result <- prop.table(result, margin=2)
    }
  }
  return(result)
}

# 加权回归
weighted_regression <- function(design, outcome, predictors, family="gaussian") {
  pred_formula <- paste(predictors, collapse=" + ")
  formula_str <- paste0(outcome, " ~ ", pred_formula)
  formula_obj <- as.formula(formula_str)

  if (family == "gaussian") {
    model <- svyglm(formula_obj, design=design, family=gaussian())
  } else if (family == "binomial") {
    model <- svyglm(formula_obj, design=design, family=binomial())
  }

  return(model)
}

# 合并多周期权重
combine_cycles_weights <- function(data, cycles=1) {
  # 对于合并多个 2 年周期:
  # 新权重 = 原始权重 / 周期数
  data$combined_wt <- data$wtmec2yr / cycles
  return(data)
}

message("NHANES survey weights scripts loaded successfully")
