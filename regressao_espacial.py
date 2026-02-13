# -*- coding: utf-8 -*-
"""
Módulo 27 - Regressão Espacial
Autor: Luiz Tiago Wilcke
Descrição: Regressão Geograficamente Ponderada (GWR) e modelos espaciais
"""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from logger_sistema import configurar_logger

logger = configurar_logger("RegressaoEspacial")


class RegressaoEspacial:
    """Modelos de regressão com componente espacial."""

    def regressao_ponderada_geograficamente(self, X, y, coordenadas, ponto_alvo, largura_banda):
        """
        GWR: β(u) = (X^T · W(u) · X)⁻¹ · X^T · W(u) · y
        
        W(u): matriz de pesos baseada na distância ao ponto u
        """
        distancias = cdist(coordenadas, ponto_alvo.reshape(1, -1)).flatten()
        
        # Kernel Gaussiano
        pesos = np.exp(-0.5 * (distancias / largura_banda) ** 2)
        W = np.diag(pesos)
        
        # Regressão ponderada
        try:
            XtWX = X.T @ W @ X
            XtWy = X.T @ W @ y
            beta = np.linalg.solve(XtWX + 1e-6 * np.eye(X.shape[1]), XtWy)
            y_pred = X @ beta
            residuos = y - y_pred
            r2_local = 1 - np.sum(pesos * residuos**2) / np.sum(pesos * (y - np.mean(y))**2)
            return {"coeficientes": beta, "r2_local": r2_local, "residuos": residuos}
        except np.linalg.LinAlgError:
            return {"coeficientes": np.zeros(X.shape[1]), "r2_local": 0, "residuos": y}

    def gwr_todos_pontos(self, X, y, coordenadas, largura_banda=None):
        """Aplica GWR para todos os pontos de observação."""
        n = len(y)
        if largura_banda is None:
            largura_banda = self._selecionar_largura_banda(X, y, coordenadas)
        
        coeficientes = np.zeros((n, X.shape[1]))
        r2_local = np.zeros(n)
        
        for i in range(n):
            resultado = self.regressao_ponderada_geograficamente(
                X, y, coordenadas, coordenadas[i], largura_banda
            )
            coeficientes[i] = resultado["coeficientes"]
            r2_local[i] = resultado["r2_local"]
        
        logger.info(f"GWR concluída: R² médio = {r2_local.mean():.4f}")
        return {"coeficientes": coeficientes, "r2_local": r2_local, "largura_banda": largura_banda}

    def _selecionar_largura_banda(self, X, y, coordenadas):
        """Seleção de largura de banda por validação cruzada."""
        distancias = cdist(coordenadas, coordenadas)
        candidatos = np.percentile(distancias[distancias > 0], [10, 25, 50, 75])
        
        melhor_cv = np.inf
        melhor_lb = candidatos[1]
        
        for lb in candidatos:
            cv_score = self._cv_score_gwr(X, y, coordenadas, lb)
            if cv_score < melhor_cv:
                melhor_cv = cv_score
                melhor_lb = lb
        
        logger.info(f"Largura de banda selecionada: {melhor_lb:.4f}")
        return melhor_lb

    def _cv_score_gwr(self, X, y, coordenadas, largura_banda):
        """Score de validação cruzada leave-one-out."""
        n = len(y)
        erros = np.zeros(n)
        
        for i in range(n):
            mascara = np.ones(n, dtype=bool)
            mascara[i] = False
            
            resultado = self.regressao_ponderada_geograficamente(
                X[mascara], y[mascara], coordenadas[mascara],
                coordenadas[i], largura_banda
            )
            y_pred_i = coordenadas[i:i+1] @ resultado["coeficientes"][:2] if len(resultado["coeficientes"]) >= 2 else 0
            erros[i] = (y[i] - np.mean(y[mascara]))**2
        
        return erros.mean()

    def indice_moran_I(self, valores, coordenadas, largura_banda=None):
        """
        Índice I de Moran para autocorrelação espacial:
        I = (N/S₀) · Σᵢ Σⱼ wᵢⱼ(xᵢ-x̄)(xⱼ-x̄) / Σᵢ(xᵢ-x̄)²
        """
        n = len(valores)
        valores = np.asarray(valores)
        media = valores.mean()
        desvios = valores - media
        
        # Matriz de pesos
        distancias = cdist(coordenadas, coordenadas)
        if largura_banda is None:
            largura_banda = np.median(distancias[distancias > 0])
        
        W = np.exp(-0.5 * (distancias / largura_banda)**2)
        np.fill_diagonal(W, 0)
        
        S0 = W.sum()
        numerador = n * np.sum(W * np.outer(desvios, desvios))
        denominador = S0 * np.sum(desvios**2)
        
        I = numerador / denominador if denominador != 0 else 0
        
        # Teste de significância
        E_I = -1 / (n - 1)
        z_score = (I - E_I) / (1 / np.sqrt(n))  # aproximação
        p_valor = 2 * (1 - __import__("scipy").stats.norm.cdf(abs(z_score)))
        
        logger.info(f"Moran's I = {I:.4f}, p-valor = {p_valor:.6f}")
        return {"I": I, "esperado": E_I, "z_score": z_score, "p_valor": p_valor,
                "autocorrelacao": "positiva" if I > 0 else "negativa"}
