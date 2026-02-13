# -*- coding: utf-8 -*-
"""
Módulo 43 - Análise de Clusters
Autor: Luiz Tiago Wilcke
Descrição: Agrupamento de regiões com padrões climatológicos similares
"""

import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from logger_sistema import configurar_logger

logger = configurar_logger("AnaliseClusters")


class AnaliseClusters:
    """Agrupamento de regiões climatológicas."""

    def kmeans(self, X, n_clusters=5):
        """K-Means clustering."""
        modelo = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = modelo.fit_predict(X)
        silhouette = silhouette_score(X, labels) if len(set(labels)) > 1 else 0
        
        logger.info(f"K-Means: {n_clusters} clusters, silhouette={silhouette:.3f}")
        return {"labels": labels, "centroides": modelo.cluster_centers_,
                "silhouette": silhouette, "inertia": modelo.inertia_}

    def selecionar_n_clusters(self, X, max_k=10):
        """Seleciona número ótimo de clusters pelo método do cotovelo."""
        inercias = []
        silhouettes = []
        
        for k in range(2, max_k + 1):
            modelo = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = modelo.fit_predict(X)
            inercias.append(modelo.inertia_)
            silhouettes.append(silhouette_score(X, labels))
        
        melhor_k = np.argmax(silhouettes) + 2
        logger.info(f"Melhor k = {melhor_k} (silhouette = {max(silhouettes):.3f})")
        
        return {"melhor_k": melhor_k, "inercias": inercias, "silhouettes": silhouettes}
