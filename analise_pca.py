# -*- coding: utf-8 -*-
"""
Módulo 42 - Análise de Componentes Principais (PCA)
Autor: Luiz Tiago Wilcke
Descrição: Análise PCA para redução de dimensionalidade e identificação de padrões
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from logger_sistema import configurar_logger

logger = configurar_logger("AnalisePCA")


class AnalisePCA:
    """Análise PCA para dados meteorológicos."""

    def __init__(self, n_componentes=None):
        self.n_componentes = n_componentes
        self.pca = None
        self.scaler = StandardScaler()

    def ajustar(self, X, variancia_explicada_minima=0.95):
        """Ajusta PCA aos dados."""
        X_norm = self.scaler.fit_transform(X)
        
        if self.n_componentes is None:
            pca_temp = PCA()
            pca_temp.fit(X_norm)
            var_cum = np.cumsum(pca_temp.explained_variance_ratio_)
            self.n_componentes = np.searchsorted(var_cum, variancia_explicada_minima) + 1
        
        self.pca = PCA(n_components=self.n_componentes)
        X_pca = self.pca.fit_transform(X_norm)
        
        logger.info(f"PCA: {self.n_componentes} componentes, variância explicada: {self.pca.explained_variance_ratio_.sum():.3f}")
        
        return {
            "componentes": X_pca,
            "variancia_explicada": self.pca.explained_variance_ratio_,
            "variancia_cumulativa": np.cumsum(self.pca.explained_variance_ratio_),
            "loadings": self.pca.components_,
            "n_componentes": self.n_componentes
        }

    def transformar(self, X):
        """Transforma novos dados."""
        X_norm = self.scaler.transform(X)
        return self.pca.transform(X_norm)
