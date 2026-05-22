"""机器学习模型训练模块"""

from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)

logger = logging.getLogger(__name__)


# 可用模型注册表
CLASSIFICATION_MODELS = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
}

REGRESSION_MODELS = {
    "linear_regression": LinearRegression,
    "random_forest": RandomForestRegressor,
}


class MLPipeline:
    """机器学习流水线"""

    def __init__(
        self,
        task: str = "classification",
        test_size: float = 0.2,
        random_state: int = 42,
        cv_folds: int = 5,
    ):
        self.task = task
        self.test_size = test_size
        self.random_state = random_state
        self.cv_folds = cv_folds
        self.model = None
        self.features: list[str] = []
        self.target: str = ""

    def train(
        self,
        df: pd.DataFrame,
        target: str,
        features: list[str] = None,
        model_name: str = "logistic_regression",
        model_params: dict = None,
    ) -> dict[str, Any]:
        """训练模型

        Args:
            df: 输入数据
            target: 目标变量列名
            features: 特征列名列表
            model_name: 模型名称
            model_params: 模型参数

        Returns:
            训练结果字典
        """
        if features is None:
            features = [c for c in df.columns if c != target]

        clean_df = df[[target] + features].dropna()
        if len(clean_df) < 10:
            raise ValueError(f"样本量不足: {len(clean_df)}")

        X = clean_df[features]
        y = clean_df[target]

        # 分割数据集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )

        # 选择模型
        model_cls = self._get_model(model_name)
        if model_params:
            model = model_cls(**model_params)
        else:
            # 仅当模型构造函数接受 random_state 时才传入
            init_params = inspect.signature(model_cls).parameters
            if "random_state" in init_params:
                model = model_cls(random_state=self.random_state)
            else:
                model = model_cls()

        # 训练
        model.fit(X_train, y_train)
        self.model = model
        self.features = features
        self.target = target

        # 评估
        y_pred = model.predict(X_test)
        metrics = self._evaluate(y_test, y_pred, X_test)

        # 交叉验证
        try:
            cv_scores = cross_val_score(
                model, X, y, cv=self.cv_folds,
                scoring="roc_auc" if self.task == "classification" else "r2",
            )
            metrics["cv_mean"] = round(cv_scores.mean(), 4)
            metrics["cv_std"] = round(cv_scores.std(), 4)
        except Exception as e:
            logger.warning(f"交叉验证失败: {e}")

        metrics["n_train"] = len(X_train)
        metrics["n_test"] = len(X_test)
        metrics["model_name"] = model_name
        metrics["features"] = features

        logger.info(f"模型训练完成: {model_name}")
        logger.info(f"  训练集: {len(X_train)}, 测试集: {len(X_test)}")

        return metrics

    def save(self, path: str | Path) -> Path:
        """将训练好的模型持久化到磁盘"""
        if self.model is None:
            raise ValueError("模型尚未训练，无法保存")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": self.model,
            "task": self.task,
            "features": self.features,
            "target": self.target,
        }, path)
        logger.info(f"模型已保存: {path}")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "MLPipeline":
        """从磁盘加载已保存的模型"""
        data = joblib.load(path)
        pipeline = cls(task=data["task"])
        pipeline.model = data["model"]
        pipeline.features = data["features"]
        pipeline.target = data["target"]
        logger.info(f"模型已加载: {path}")
        return pipeline

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """使用已训练的模型预测"""
        if self.model is None:
            raise ValueError("模型尚未训练")
        return self.model.predict(X[self.features])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """预测概率（分类任务）"""
        if self.model is None:
            raise ValueError("模型尚未训练")
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X[self.features])
        raise AttributeError("当前模型不支持 predict_proba")

    def _get_model(self, name: str):
        """获取模型类"""
        if self.task == "classification":
            if name not in CLASSIFICATION_MODELS:
                raise ValueError(f"不支持的分类模型: {name}")
            return CLASSIFICATION_MODELS[name]
        else:
            if name not in REGRESSION_MODELS:
                raise ValueError(f"不支持的回归模型: {name}")
            return REGRESSION_MODELS[name]

    def _evaluate(
        self, y_true: np.ndarray, y_pred: np.ndarray, X_test: pd.DataFrame = None
    ) -> dict[str, Any]:
        """计算评估指标"""
        metrics = {}

        if self.task == "classification":
            metrics["accuracy"] = round(accuracy_score(y_true, y_pred), 4)
            metrics["f1_score"] = round(f1_score(y_true, y_pred, average="weighted"), 4)
            try:
                if X_test is not None and hasattr(self.model, "predict_proba"):
                    y_proba = self.model.predict_proba(X_test)[:, 1]
                    metrics["roc_auc"] = round(roc_auc_score(y_true, y_proba), 4)
            except Exception as e:
                logger.warning(f"ROC-AUC 计算失败: {e}")
        else:
            metrics["r2"] = round(r2_score(y_true, y_pred), 4)
            metrics["mae"] = round(mean_absolute_error(y_true, y_pred), 4)
            metrics["rmse"] = round(np.sqrt(mean_squared_error(y_true, y_pred)), 4)

        return metrics

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """获取特征重要性"""
        if hasattr(self.model, "feature_importances_"):
            return pd.DataFrame({
                "feature": self.features,
                "importance": self.model.feature_importances_,
            }).sort_values("importance", ascending=False)

        if hasattr(self.model, "coef_"):
            coefs = self.model.coef_
            if coefs.ndim > 1:
                coefs = coefs[0]
            return pd.DataFrame({
                "feature": self.features,
                "coefficient": coefs,
            }).sort_values("coefficient", ascending=False)

        return None

    def grid_search(
        self,
        df: pd.DataFrame,
        target: str,
        features: list[str],
        model_name: str,
        param_grid: dict,
    ) -> dict[str, Any]:
        """网格搜索超参数"""
        clean_df = df[[target] + features].dropna()
        X, y = clean_df[features], clean_df[target]

        model_cls = self._get_model(model_name)
        base_model = model_cls()

        cv = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        ) if self.task == "classification" else self.cv_folds

        grid = GridSearchCV(
            base_model, param_grid, cv=cv, scoring="roc_auc" if self.task == "classification" else "r2",
            n_jobs=-1, verbose=0,
        )
        grid.fit(X, y)

        self.model = grid.best_estimator_
        self.features = features
        self.target = target

        logger.info(f"网格搜索完成: 最佳参数 {grid.best_params_}")
        return {
            "best_params": grid.best_params_,
            "best_score": round(grid.best_score_, 4),
            "cv_results": pd.DataFrame(grid.cv_results_),
        }

    @staticmethod
    def list_available_models(task: str = "classification") -> list[str]:
        """列出可用模型"""
        if task == "classification":
            return list(CLASSIFICATION_MODELS.keys())
        return list(REGRESSION_MODELS.keys())
