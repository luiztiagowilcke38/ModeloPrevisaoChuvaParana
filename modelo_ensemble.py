# -*- coding: utf-8 -*-
"""
Módulo 33 - Modelo Ensemble
Autor: Luiz Tiago Wilcke
Descrição: Ensemble de modelos com stacking e blending
"""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from logger_sistema import configurar_logger

logger = configurar_logger("ModeloEnsemble")


class ModeloEnsemble:
    """Combina múltiplos modelos via ensemble."""

    def __init__(self):
        self.modelos_base = {}
        self.meta_modelo = None
        self.pesos = None

    def adicionar_modelo(self, nome, modelo):
        """Adiciona modelo base ao ensemble."""
        self.modelos_base[nome] = modelo
        logger.info(f"Modelo '{nome}' adicionado ao ensemble")

    def stacking(self, X_treino, y_treino, X_teste, previsoes_base_treino, previsoes_base_teste):
        """
        Stacking: usa previsões dos modelos base como features para meta-modelo.
        
        Nível 0: Modelos base → previsões
        Nível 1: Meta-modelo (Ridge) → combinação ótima
        """
        meta_X_treino = np.column_stack(list(previsoes_base_treino.values()))
        meta_X_teste = np.column_stack(list(previsoes_base_teste.values()))
        
        self.meta_modelo = Ridge(alpha=1.0)
        self.meta_modelo.fit(meta_X_treino, y_treino)
        
        previsao_final = self.meta_modelo.predict(meta_X_teste)
        
        self.pesos = dict(zip(previsoes_base_treino.keys(), self.meta_modelo.coef_))
        logger.info(f"Stacking treinado. Pesos: {self.pesos}")
        
        return previsao_final

    def media_ponderada(self, previsoes, pesos=None):
        """Combinação por média ponderada."""
        nomes = list(previsoes.keys())
        
        if pesos is None:
            pesos = {n: 1.0 / len(nomes) for n in nomes}
        
        resultado = np.zeros_like(list(previsoes.values())[0])
        peso_total = 0
        
        for nome in nomes:
            w = pesos.get(nome, 1.0 / len(nomes))
            resultado += w * previsoes[nome]
            peso_total += w
        
        return resultado / peso_total

    def blending(self, previsoes_treino, y_treino, previsoes_teste, alpha=0.5):
        """
        Blending: split fixo para treino do meta-modelo.
        Mais simples que stacking, menos propenso a overfitting.
        """
        meta_X = np.column_stack(list(previsoes_treino.values()))
        meta_X_teste = np.column_stack(list(previsoes_teste.values()))
        
        # Split o treino em duas partes
        n = len(y_treino)
        meio = int(n * (1 - alpha))
        
        meta_modelo = Ridge(alpha=1.0)
        meta_modelo.fit(meta_X[meio:], y_treino[meio:])
        
        return meta_modelo.predict(meta_X_teste)

    def calcular_pesos_otimos(self, previsoes_validacao, y_validacao):
        """
        Calcula pesos ótimos minimizando MSE no conjunto de validação.
        """
        from scipy.optimize import minimize
        
        valores = np.column_stack(list(previsoes_validacao.values()))
        nomes = list(previsoes_validacao.keys())
        n_modelos = len(nomes)
        
        def objetivo(w):
            w_norm = np.abs(w) / np.abs(w).sum()
            previsao = valores @ w_norm
            return np.mean((y_validacao - previsao)**2)
        
        w0 = np.ones(n_modelos) / n_modelos
        resultado = minimize(objetivo, w0, method="Nelder-Mead")
        
        pesos_otimos = np.abs(resultado.x) / np.abs(resultado.x).sum()
        self.pesos = dict(zip(nomes, pesos_otimos))
        
        logger.info(f"Pesos ótimos: {self.pesos}")
        return self.pesos

    def prever_ensemble(self, previsoes):
        """Gera previsão do ensemble usando pesos calculados."""
        if self.meta_modelo:
            meta_X = np.column_stack(list(previsoes.values()))
            return self.meta_modelo.predict(meta_X)
        elif self.pesos:
            return self.media_ponderada(previsoes, self.pesos)
        else:
            return self.media_ponderada(previsoes)
