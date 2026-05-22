# Kaplan-Meier 生存曲线和 Cox 比例风险模型
# 被 r_bridge.runner.RBridge 调用

# 安装和加载依赖
if (!require("survival", quietly=TRUE)) install.packages("survival")
if (!require("survminer", quietly=TRUE)) install.packages("survminer")
library(survival)
library(survminer)

# Kaplan-Meier 分析
km_analysis <- function(data, time_col, event_col, group_col=NULL) {
  formula_str <- paste0("Surv(", time_col, ", ", event_col, ")")
  if (!is.null(group_col)) {
    formula_str <- paste0(formula_str, " ~ ", group_col)
  } else {
    formula_str <- paste0(formula_str, " ~ 1")
  }
  formula_obj <- as.formula(formula_str)

  fit <- survfit(formula_obj, data=data)

  # 提取结果
  result <- data.frame(
    time = fit$time,
    n_risk = fit$n.risk,
    n_event = fit$n.event,
    survival = fit$surv,
    se = fit$std.err,
    lower = fit$lower,
    upper = fit$upper
  )

  # 添加分组信息
  if (!is.null(group_col) && !is.null(fit$strata)) {
    strata <- rep(names(fit$strata), fit$strata)
    result$strata <- strata
  }

  return(result)
}

# Cox 比例风险模型
cox_analysis <- function(data, time_col, event_col, predictors) {
  pred_formula <- paste(predictors, collapse=" + ")
  formula_str <- paste0("Surv(", time_col, ", ", event_col, ") ~ ", pred_formula)
  formula_obj <- as.formula(formula_str)

  model <- coxph(formula_obj, data=data)
  summary_model <- summary(model)

  # 提取系数
  coef_df <- data.frame(
    variable = names(coef(model)),
    hr = exp(coef(model)),
    ci_lower = exp(confint(model)[,1]),
    ci_upper = exp(confint(model)[,2]),
    p_value = summary_model$coefficients[, "Pr(>|z|)"],
    n = nrow(data)
  )
  rownames(coef_df) <- NULL

  # 模型整体检验
  model_stats <- data.frame(
    likelihood_ratio_test = summary_model$logtest[3],
    wald_test = summary_model$waldtest[3],
    concordance = summary_model$concordance[1],
    n = summary_model$n
  )

  return(list(
    coefficients = coef_df,
    model_stats = model_stats
  ))
}

# 生成森林图
forest_plot <- function(cox_result, title="Forest Plot") {
  library(ggplot2)

  df <- cox_result$coefficients
  df$variable <- factor(df$variable, levels=rev(df$variable))

  p <- ggplot(df, aes(x=hr, y=variable)) +
    geom_vline(xintercept=1, linetype="dashed", color="gray50") +
    geom_errorbarh(aes(xmin=ci_lower, xmax=ci_upper), height=0.2) +
    geom_point(size=3, color="steelblue") +
    scale_x_log10() +
    labs(title=title, x="Hazard Ratio (95% CI)", y="") +
    theme_minimal() +
    theme(
      plot.title = element_text(hjust=0.5, face="bold"),
      panel.grid.minor = element_blank()
    )

  return(p)
}

message("R survival analysis scripts loaded successfully")
