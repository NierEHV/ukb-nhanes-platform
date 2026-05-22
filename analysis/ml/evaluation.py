"""模型评估与解释模块"""

from __future__ import annotations

import logging
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    confusion_matrix,
    roc_curve,
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """模型评估器"""

    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """计算分类性能指标"""
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # 召回率
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # 特异度
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0    # 精确率
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        f1 = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0

        return {
            "accuracy": round(accuracy, 4),
            "sensitivity": round(sensitivity, 4),
            "specificity": round(specificity, 4),
            "precision": round(precision, 4),
            "f1_score": round(f1, 4),
            "positive_predictive_value": round(precision, 4),
            "negative_predictive_value": round(tn / (tn + fn), 4) if (tn + fn) > 0 else 0,
        }

    @staticmethod
    def find_optimal_cutoff(y_true: np.ndarray, y_score: np.ndarray) -> dict:
        """通过 Youden 指数寻找最优截断值"""
        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        youden = tpr - fpr
        idx = np.argmax(youden)
        return {
            "optimal_threshold": round(thresholds[idx], 4),
            "sensitivity": round(tpr[idx], 4),
            "specificity": round(1 - fpr[idx], 4),
            "youden_index": round(youden[idx], 4),
        }

    @staticmethod
    def plot_confusion_matrix(
        y_true: np.ndarray, y_pred: np.ndarray, labels: Optional[list[str]] = None,
        title: str = "Confusion Matrix", save_path: str = None,
    ) -> plt.Figure:
        """绘制混淆矩阵"""
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred,
            display_labels=labels,
            cmap="Blues",
            ax=ax,
        )
        ax.set_title(title)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    @staticmethod
    def plot_roc_curve(
        y_true: np.ndarray, y_score: np.ndarray,
        title: str = "ROC Curve", save_path: str = None,
    ) -> plt.Figure:
        """绘制 ROC 曲线"""
        fig, ax = plt.subplots(figsize=(6, 5))
        RocCurveDisplay.from_predictions(y_true, y_score, ax=ax)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax.set_title(title)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig
