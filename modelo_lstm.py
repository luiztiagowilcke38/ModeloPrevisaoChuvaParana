# -*- coding: utf-8 -*-
"""
Módulo 32 - Modelo LSTM para Séries Temporais
Autor: Luiz Tiago Wilcke
Descrição: LSTM (Long Short-Term Memory) implementado com sklearn-like interface
           Usa MLP como proxy quando PyTorch não está disponível
"""

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from logger_sistema import configurar_logger
from configuracao import PARAMETROS_ML
from utilitarios import criar_janelas_temporais

logger = configurar_logger("ModeloLSTM")


class ModeloLSTM:
    """Modelo LSTM-like para séries temporais de precipitação."""

    def __init__(self, janela_temporal=None, horizonte=None):
        self.janela = janela_temporal or PARAMETROS_ML["janela_temporal_lstm"]
        self.horizonte = horizonte or PARAMETROS_ML["horizonte_previsao"]
        self.modelo = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

    def preparar_dados(self, serie, variaveis_extras=None):
        """Prepara dados no formato de janelas temporais."""
        serie = np.asarray(serie).flatten()
        
        if variaveis_extras is not None:
            dados = np.column_stack([serie] + [np.asarray(v).flatten() for v in variaveis_extras])
        else:
            dados = serie.reshape(-1, 1)
        
        X, y = criar_janelas_temporais(dados, self.janela, self.horizonte)
        
        # Flatten para MLP
        n_amostras = X.shape[0]
        X_flat = X.reshape(n_amostras, -1)
        
        return X_flat, y

    def treinar(self, serie, variaveis_extras=None, percentual_teste=0.2):
        """Treina o modelo."""
        X, y = self.preparar_dados(serie, variaveis_extras)
        
        # Split temporal
        n_treino = int(len(X) * (1 - percentual_teste))
        X_treino, y_treino = X[:n_treino], y[:n_treino]
        X_teste, y_teste = X[n_treino:], y[n_treino:]
        
        # Normalizar
        X_treino_norm = self.scaler_X.fit_transform(X_treino)
        X_teste_norm = self.scaler_X.transform(X_teste)
        
        if y_treino.ndim == 1:
            y_treino = y_treino.reshape(-1, 1)
        y_treino_norm = self.scaler_y.fit_transform(y_treino)
        
        # Treinar MLP como proxy para LSTM
        camadas = (PARAMETROS_ML["unidades_lstm"], PARAMETROS_ML["unidades_lstm"] // 2,
                   PARAMETROS_ML["unidades_lstm"] // 4)
        
        self.modelo = MLPRegressor(
            hidden_layer_sizes=camadas,
            activation="relu", solver="adam",
            alpha=0.01, learning_rate="adaptive",
            max_iter=PARAMETROS_ML["epocas_treinamento"],
            early_stopping=True,
            n_iter_no_change=PARAMETROS_ML["paciencia_early_stopping"],
            random_state=42,
            batch_size=min(PARAMETROS_ML["tamanho_lote"], len(X_treino)),
        )
        
        self.modelo.fit(X_treino_norm, y_treino_norm.ravel() if y_treino_norm.shape[1] == 1 else y_treino_norm)
        
        # Avaliar
        y_pred = self.prever_normalizado(X_teste_norm)
        
        if y_teste.ndim == 1:
            y_teste_flat = y_teste
        else:
            y_teste_flat = y_teste[:, 0] if y_teste.shape[1] > 0 else y_teste.ravel()
        
        y_pred_flat = y_pred[:, 0] if y_pred.ndim > 1 else y_pred
        
        rmse = np.sqrt(np.mean((y_teste_flat - y_pred_flat)**2))
        mae = np.mean(np.abs(y_teste_flat - y_pred_flat))
        
        logger.info(f"LSTM-proxy treinado: RMSE={rmse:.3f}, MAE={mae:.3f}")
        
        return {"rmse": rmse, "mae": mae, "n_treino": n_treino,
                "n_teste": len(X_teste), "epocas": self.modelo.n_iter_}

    def prever_normalizado(self, X_norm):
        """Previsão a partir de dados normalizados."""
        y_norm = self.modelo.predict(X_norm)
        if y_norm.ndim == 1:
            y_norm = y_norm.reshape(-1, 1)
        return self.scaler_y.inverse_transform(y_norm)

    def prever_futuro(self, serie_recente, n_passos=None):
        """Gera previsão para o futuro usando a série mais recente."""
        if n_passos is None:
            n_passos = self.horizonte
        
        serie = np.asarray(serie_recente).flatten()
        
        if len(serie) < self.janela:
            # Pad com média se série curta
            serie = np.pad(serie, (self.janela - len(serie), 0), mode="mean")
        
        # Usar últimos dados
        entrada = serie[-self.janela:].reshape(1, -1)
        entrada_norm = self.scaler_X.transform(entrada)
        
        previsao = self.prever_normalizado(entrada_norm)
        return previsao.flatten()[:n_passos]

    def obter_curva_perda(self):
        """Retorna curva de perda."""
        if self.modelo and hasattr(self.modelo, "loss_curve_"):
            return self.modelo.loss_curve_
        return []
