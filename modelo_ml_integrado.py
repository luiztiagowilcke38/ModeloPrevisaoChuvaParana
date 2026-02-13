# -*- coding: utf-8 -*-
"""
Módulo 46 - Modelo de Machine Learning Integrado
Autor: Luiz Tiago Wilcke
Descrição: Integra todos os modelos de ML e gera previsões ensemble
"""

import numpy as np
from sklearn.model_selection import train_test_split
from modelo_random_forest import ModeloRandomForest
from modelo_rede_neural import ModeloRedeNeural
from modelo_lstm import ModeloLSTM
from modelo_xgboost import ModeloXGBoost
from modelo_ensemble import ModeloEnsemble
from avaliador_modelos import AvaliadorModelos
from logger_sistema import configurar_logger

logger = configurar_logger("ModeloMLIntegrado")


class ModeloMLIntegrado:
    """Integra todos os modelos de Machine Learning."""

    def __init__(self):
        self.rf = ModeloRandomForest()
        self.nn = ModeloRedeNeural()
        self.lstm = ModeloLSTM()
        self.xgb = ModeloXGBoost()
        self.ensemble = ModeloEnsemble()
        self.avaliador = AvaliadorModelos()

    def treinar_todos(self, X, y, percentual_teste=0.2):
        """Treina todos os modelos."""
        n = len(X)
        n_treino = int(n * (1 - percentual_teste))
        
        X_treino, X_teste = X[:n_treino], X[n_treino:]
        y_treino, y_teste = y[:n_treino], y[n_treino:]
        
        previsoes_treino = {}
        previsoes_teste = {}
        metricas = {}
        
        # 1. Random Forest
        logger.info("Treinando Random Forest...")
        try:
            self.rf.treinar_random_forest(X_treino, y_treino)
            previsoes_treino["RF"] = self.rf.prever(X_treino, "rf")
            previsoes_teste["RF"] = self.rf.prever(X_teste, "rf")
            metricas["RF"] = self.avaliador.calcular_metricas(y_teste, previsoes_teste["RF"], "RF")
        except Exception as e:
            logger.warning(f"RF falhou: {e}")
        
        # 2. Gradient Boosting
        logger.info("Treinando Gradient Boosting...")
        try:
            self.rf.treinar_gradient_boosting(X_treino, y_treino)
            previsoes_treino["GB"] = self.rf.prever(X_treino, "gb")
            previsoes_teste["GB"] = self.rf.prever(X_teste, "gb")
            metricas["GB"] = self.avaliador.calcular_metricas(y_teste, previsoes_teste["GB"], "GB")
        except Exception as e:
            logger.warning(f"GB falhou: {e}")
        
        # 3. XGBoost
        logger.info("Treinando XGBoost...")
        try:
            self.xgb.treinar_xgboost(X_treino, y_treino)
            previsoes_treino["XGB"] = self.xgb.prever(X_treino, "xgb")
            previsoes_teste["XGB"] = self.xgb.prever(X_teste, "xgb")
            metricas["XGB"] = self.avaliador.calcular_metricas(y_teste, previsoes_teste["XGB"], "XGB")
        except Exception as e:
            logger.warning(f"XGBoost falhou: {e}")
        
        # 4. Rede Neural
        logger.info("Treinando Rede Neural...")
        try:
            self.nn.treinar(X_treino, y_treino)
            previsoes_treino["MLP"] = self.nn.prever(X_treino)
            previsoes_teste["MLP"] = self.nn.prever(X_teste)
            metricas["MLP"] = self.avaliador.calcular_metricas(y_teste, previsoes_teste["MLP"], "MLP")
        except Exception as e:
            logger.warning(f"MLP falhou: {e}")
        
        # 5. Ensemble
        if len(previsoes_teste) >= 2:
            logger.info("Calculando Ensemble...")
            try:
                self.ensemble.calcular_pesos_otimos(previsoes_teste, y_teste)
                previsao_ensemble = self.ensemble.prever_ensemble(previsoes_teste)
                metricas["Ensemble"] = self.avaliador.calcular_metricas(y_teste, previsao_ensemble, "Ensemble")
                previsoes_teste["Ensemble"] = previsao_ensemble
            except Exception as e:
                logger.warning(f"Ensemble falhou: {e}")
        
        # Comparação
        comparacao = self.avaliador.comparar_modelos(y_teste, previsoes_teste)
        
        return {
            "metricas": metricas, "comparacao": comparacao,
            "previsoes_teste": previsoes_teste, "y_teste": y_teste,
            "X_teste": X_teste, "importancia_features": self.rf.importancias,
        }

    def prever_futuro(self, X_futuro):
        """Gera previsões para dados futuros."""
        previsoes = {}
        
        if self.rf.modelo_rf:
            previsoes["RF"] = self.rf.prever(X_futuro, "rf")
        if self.rf.modelo_gb:
            previsoes["GB"] = self.rf.prever(X_futuro, "gb")
        if self.xgb.modelo_xgb:
            previsoes["XGB"] = self.xgb.prever(X_futuro, "xgb")
        if self.nn.modelo:
            previsoes["MLP"] = self.nn.prever(X_futuro)
        
        if previsoes:
            previsoes["Ensemble"] = self.ensemble.prever_ensemble(previsoes)
        
        return previsoes
