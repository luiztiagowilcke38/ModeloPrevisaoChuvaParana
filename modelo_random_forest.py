# -*- coding: utf-8 -*-
"""
Módulo 30 - Modelo Random Forest e Gradient Boosting
Autor: Luiz Tiago Wilcke
Descrição: Modelos baseados em árvores para previsão de precipitação
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os

from configuracao import PARAMETROS_ML, DIRETORIO_MODELOS
from logger_sistema import configurar_logger

logger = configurar_logger("ModeloRandomForest")


class ModeloRandomForest:
    """Modelos baseados em árvores de decisão."""

    def __init__(self):
        self.modelo_rf = None
        self.modelo_gb = None
        self.modelo_classificador = None
        self.importancias = None

    def treinar_random_forest(self, X_treino, y_treino):
        """Treina Random Forest Regressor."""
        self.modelo_rf = RandomForestRegressor(
            n_estimators=PARAMETROS_ML["numero_arvores_rf"],
            max_depth=PARAMETROS_ML["profundidade_maxima_rf"],
            min_samples_split=5, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        )
        self.modelo_rf.fit(X_treino, y_treino)
        self.importancias = self.modelo_rf.feature_importances_
        logger.info(f"Random Forest treinada: {PARAMETROS_ML['numero_arvores_rf']} árvores")
        return self.modelo_rf

    def treinar_gradient_boosting(self, X_treino, y_treino):
        """Treina Gradient Boosting Regressor."""
        self.modelo_gb = GradientBoostingRegressor(
            n_estimators=min(PARAMETROS_ML["numero_estimadores_gb"], 500),
            learning_rate=PARAMETROS_ML["taxa_aprendizado_gb"],
            max_depth=6, subsample=0.8, random_state=42
        )
        self.modelo_gb.fit(X_treino, y_treino)
        logger.info("Gradient Boosting treinado")
        return self.modelo_gb

    def treinar_classificador_chuva(self, X_treino, y_treino_binario):
        """Treina classificador RF para ocorrência de chuva."""
        self.modelo_classificador = RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        )
        self.modelo_classificador.fit(X_treino, y_treino_binario)
        logger.info("Classificador de chuva treinado")
        return self.modelo_classificador

    def prever(self, X, modelo="rf"):
        """Gera previsões."""
        if modelo == "rf" and self.modelo_rf:
            return self.modelo_rf.predict(X)
        elif modelo == "gb" and self.modelo_gb:
            return self.modelo_gb.predict(X)
        elif modelo == "classificador" and self.modelo_classificador:
            return self.modelo_classificador.predict_proba(X)[:, 1]
        raise ValueError(f"Modelo '{modelo}' não disponível")

    def validacao_cruzada_temporal(self, X, y, n_splits=5, modelo="rf"):
        """Validação cruzada temporal (TimeSeriesSplit)."""
        tscv = TimeSeriesSplit(n_splits=n_splits)
        
        if modelo == "rf":
            estimador = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
        else:
            estimador = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, random_state=42)
        
        scores_rmse = []
        scores_mae = []
        
        for treino_idx, teste_idx in tscv.split(X):
            X_tr, X_te = X[treino_idx], X[teste_idx]
            y_tr, y_te = y[treino_idx], y[teste_idx]
            
            estimador.fit(X_tr, y_tr)
            y_pred = estimador.predict(X_te)
            
            scores_rmse.append(np.sqrt(mean_squared_error(y_te, y_pred)))
            scores_mae.append(mean_absolute_error(y_te, y_pred))
        
        resultado = {
            "rmse_medio": np.mean(scores_rmse), "rmse_std": np.std(scores_rmse),
            "mae_medio": np.mean(scores_mae), "mae_std": np.std(scores_mae),
        }
        logger.info(f"CV {modelo}: RMSE={resultado['rmse_medio']:.3f}±{resultado['rmse_std']:.3f}")
        return resultado

    def obter_importancia_features(self, nomes_features=None):
        """Retorna importância das features."""
        if self.importancias is None:
            return None
        
        importancias = self.importancias
        if nomes_features is None:
            nomes_features = [f"feature_{i}" for i in range(len(importancias))]
        
        df = pd.DataFrame({"feature": nomes_features, "importancia": importancias})
        return df.sort_values("importancia", ascending=False).reset_index(drop=True)

    def salvar_modelo(self, caminho=None, nome="random_forest"):
        """Salva modelo treinado."""
        if caminho is None:
            caminho = os.path.join(DIRETORIO_MODELOS, f"{nome}.joblib")
        os.makedirs(os.path.dirname(caminho), exist_ok=True)
        modelo = self.modelo_rf if self.modelo_rf else self.modelo_gb
        if modelo:
            joblib.dump(modelo, caminho)
            logger.info(f"Modelo salvo: {caminho}")

    def carregar_modelo(self, caminho):
        """Carrega modelo salvo."""
        self.modelo_rf = joblib.load(caminho)
        self.importancias = self.modelo_rf.feature_importances_
        logger.info(f"Modelo carregado: {caminho}")
