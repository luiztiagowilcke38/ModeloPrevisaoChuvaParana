# -*- coding: utf-8 -*-
"""
Módulo 34 - Modelo XGBoost e LightGBM
Autor: Luiz Tiago Wilcke
Descrição: Gradient boosting avançado com XGBoost e LightGBM
"""

import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
from logger_sistema import configurar_logger

logger = configurar_logger("ModeloXGBoost")


class ModeloXGBoost:
    """Modelos XGBoost e LightGBM para previsão."""

    def __init__(self):
        self.modelo_xgb = None
        self.modelo_lgbm = None

    def treinar_xgboost(self, X_treino, y_treino, X_val=None, y_val=None):
        """Treina XGBoost Regressor."""
        try:
            import xgboost as xgb
            
            params = {
                "objective": "reg:squarederror",
                "max_depth": 8, "learning_rate": 0.05,
                "n_estimators": 500, "subsample": 0.8,
                "colsample_bytree": 0.8, "min_child_weight": 3,
                "reg_alpha": 0.1, "reg_lambda": 1.0,
                "random_state": 42, "n_jobs": -1,
            }
            
            self.modelo_xgb = xgb.XGBRegressor(**params)
            
            if X_val is not None and y_val is not None:
                self.modelo_xgb.fit(X_treino, y_treino,
                                   eval_set=[(X_val, y_val)],
                                   verbose=False)
            else:
                self.modelo_xgb.fit(X_treino, y_treino)
            
            logger.info("XGBoost treinado com sucesso")
            return self.modelo_xgb
            
        except ImportError:
            logger.warning("XGBoost não disponível, usando GradientBoosting do sklearn")
            from sklearn.ensemble import GradientBoostingRegressor
            self.modelo_xgb = GradientBoostingRegressor(
                n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42
            )
            self.modelo_xgb.fit(X_treino, y_treino)
            return self.modelo_xgb

    def treinar_lightgbm(self, X_treino, y_treino, X_val=None, y_val=None):
        """Treina LightGBM Regressor."""
        try:
            import lightgbm as lgb
            
            self.modelo_lgbm = lgb.LGBMRegressor(
                objective="regression", num_leaves=63,
                learning_rate=0.05, n_estimators=500,
                subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=1.0,
                random_state=42, n_jobs=-1, verbose=-1,
            )
            
            if X_val is not None and y_val is not None:
                self.modelo_lgbm.fit(X_treino, y_treino,
                                    eval_set=[(X_val, y_val)],
                                    callbacks=[lgb.early_stopping(50, verbose=False)])
            else:
                self.modelo_lgbm.fit(X_treino, y_treino)
            
            logger.info("LightGBM treinado com sucesso")
            return self.modelo_lgbm
            
        except ImportError:
            logger.warning("LightGBM não disponível, usando RandomForest")
            from sklearn.ensemble import RandomForestRegressor
            self.modelo_lgbm = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
            self.modelo_lgbm.fit(X_treino, y_treino)
            return self.modelo_lgbm

    def prever(self, X, modelo="xgb"):
        """Gera previsões."""
        if modelo == "xgb" and self.modelo_xgb:
            return self.modelo_xgb.predict(X)
        elif modelo == "lgbm" and self.modelo_lgbm:
            return self.modelo_lgbm.predict(X)
        raise ValueError(f"Modelo '{modelo}' não disponível")

    def importancia_features(self, modelo="xgb"):
        """Retorna importância das features."""
        if modelo == "xgb" and self.modelo_xgb:
            return self.modelo_xgb.feature_importances_
        elif modelo == "lgbm" and self.modelo_lgbm:
            return self.modelo_lgbm.feature_importances_
        return None
