# -*- coding: utf-8 -*-
"""
Módulo 31 - Rede Neural Profunda (MLP)
Autor: Luiz Tiago Wilcke
Descrição: MLP com sklearn para previsão de precipitação
"""

import numpy as np
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib, os

from configuracao import PARAMETROS_ML, DIRETORIO_MODELOS
from logger_sistema import configurar_logger

logger = configurar_logger("ModeloRedeNeural")


class ModeloRedeNeural:
    """Rede Neural MLP para previsão de precipitação."""

    def __init__(self):
        self.modelo = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

    def treinar(self, X_treino, y_treino):
        """Treina MLP Regressor."""
        X_norm = self.scaler_X.fit_transform(X_treino)
        y_norm = self.scaler_y.fit_transform(y_treino.reshape(-1, 1)).ravel()
        
        camadas = tuple(PARAMETROS_ML["neuronios_camada_oculta"])
        self.modelo = MLPRegressor(
            hidden_layer_sizes=camadas,
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate="adaptive",
            learning_rate_init=PARAMETROS_ML["taxa_aprendizado_nn"],
            max_iter=PARAMETROS_ML["epocas_treinamento"],
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=PARAMETROS_ML["paciencia_early_stopping"],
            random_state=42,
            batch_size=min(PARAMETROS_ML["tamanho_lote"], len(X_treino)),
        )
        self.modelo.fit(X_norm, y_norm)
        logger.info(f"MLP treinada: {camadas}, {self.modelo.n_iter_} épocas")
        return self.modelo

    def prever(self, X):
        """Gera previsões."""
        X_norm = self.scaler_X.transform(X)
        y_norm = self.modelo.predict(X_norm)
        return self.scaler_y.inverse_transform(y_norm.reshape(-1, 1)).ravel()

    def obter_curva_perda(self):
        """Retorna a curva de perda durante o treinamento."""
        if self.modelo and hasattr(self.modelo, "loss_curve_"):
            return self.modelo.loss_curve_
        return []

    def validacao_cruzada(self, X, y, n_splits=5):
        """Validação cruzada temporal."""
        tscv = TimeSeriesSplit(n_splits=n_splits)
        scores = []
        
        for treino_idx, teste_idx in tscv.split(X):
            scaler_X = StandardScaler()
            scaler_y = StandardScaler()
            
            X_tr = scaler_X.fit_transform(X[treino_idx])
            y_tr = scaler_y.fit_transform(y[treino_idx].reshape(-1, 1)).ravel()
            X_te = scaler_X.transform(X[teste_idx])
            
            modelo = MLPRegressor(hidden_layer_sizes=(128, 64, 32), max_iter=100,
                                 early_stopping=True, random_state=42)
            modelo.fit(X_tr, y_tr)
            
            y_pred = scaler_y.inverse_transform(modelo.predict(X_te).reshape(-1, 1)).ravel()
            scores.append(np.sqrt(mean_squared_error(y[teste_idx], y_pred)))
        
        resultado = {"rmse_medio": np.mean(scores), "rmse_std": np.std(scores)}
        logger.info(f"MLP CV: RMSE={resultado['rmse_medio']:.3f}±{resultado['rmse_std']:.3f}")
        return resultado

    def salvar(self, nome="rede_neural"):
        """Salva modelo e scalers."""
        caminho = os.path.join(DIRETORIO_MODELOS, f"{nome}.joblib")
        os.makedirs(os.path.dirname(caminho), exist_ok=True)
        joblib.dump({"modelo": self.modelo, "scaler_X": self.scaler_X, "scaler_y": self.scaler_y}, caminho)
        logger.info(f"Modelo MLP salvo: {caminho}")
