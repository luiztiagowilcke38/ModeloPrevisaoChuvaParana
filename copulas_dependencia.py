# -*- coding: utf-8 -*-
"""
Módulo 25 - Cópulas e Dependência Espacial
Autor: Luiz Tiago Wilcke
Descrição: Cópulas para modelagem de dependência espacial entre estações
"""

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
from logger_sistema import configurar_logger

logger = configurar_logger("CopulasDependencia")


class CopulasDependencia:
    """Modelagem de dependência espacial via cópulas."""

    def copula_gaussiana(self, u1, u2, rho):
        """
        Cópula Gaussiana: C(u₁,u₂) = Φ₂(Φ⁻¹(u₁), Φ⁻¹(u₂); ρ)
        """
        x1 = stats.norm.ppf(np.clip(u1, 1e-6, 1-1e-6))
        x2 = stats.norm.ppf(np.clip(u2, 1e-6, 1-1e-6))
        return stats.multivariate_normal.cdf(
            np.column_stack([x1, x2]),
            mean=[0, 0], cov=[[1, rho], [rho, 1]]
        )

    def copula_clayton(self, u1, u2, theta):
        """
        Cópula de Clayton: C(u₁,u₂) = (u₁^{-θ} + u₂^{-θ} - 1)^{-1/θ}
        Captura dependência na cauda inferior.
        """
        u1 = np.clip(u1, 1e-6, 1-1e-6)
        u2 = np.clip(u2, 1e-6, 1-1e-6)
        if theta <= 0:
            return u1 * u2
        return np.maximum((u1**(-theta) + u2**(-theta) - 1), 1e-10)**(-1/theta)

    def copula_gumbel(self, u1, u2, theta):
        """
        Cópula de Gumbel: C(u₁,u₂) = exp{-[(-ln u₁)^θ + (-ln u₂)^θ]^{1/θ}}
        Captura dependência na cauda superior.
        """
        u1 = np.clip(u1, 1e-6, 1-1e-6)
        u2 = np.clip(u2, 1e-6, 1-1e-6)
        if theta < 1:
            theta = 1
        A = (-np.log(u1))**theta + (-np.log(u2))**theta
        return np.exp(-A**(1/theta))

    def calcular_tau_kendall(self, x, y):
        """
        Tau de Kendall para medir dependência monotônica:
        τ = (C - D) / (C + D)
        """
        tau, p_valor = stats.kendalltau(x, y)
        return tau, p_valor

    def ajustar_copula(self, dados1, dados2, familia="gaussiana"):
        """Ajusta uma cópula aos dados."""
        # Transformar para uniformes marginais (rank-based)
        n = len(dados1)
        u1 = stats.rankdata(dados1) / (n + 1)
        u2 = stats.rankdata(dados2) / (n + 1)
        
        tau, _ = self.calcular_tau_kendall(dados1, dados2)
        
        if familia == "gaussiana":
            rho = np.sin(np.pi * tau / 2)  # Relação tau-rho para Gaussiana
            return {"familia": "gaussiana", "rho": rho, "tau_kendall": tau}
        
        elif familia == "clayton":
            theta = 2 * tau / (1 - tau) if tau < 1 else 10
            theta = max(theta, 0.01)
            return {"familia": "clayton", "theta": theta, "tau_kendall": tau}
        
        elif familia == "gumbel":
            theta = 1 / (1 - tau) if tau < 1 else 10
            theta = max(theta, 1)
            return {"familia": "gumbel", "theta": theta, "tau_kendall": tau}
        
        return {"familia": familia, "tau_kendall": tau}

    def matriz_dependencia_espacial(self, dados_estacoes):
        """
        Calcula matriz de dependência espacial entre todas as estações.
        """
        n_estacoes = dados_estacoes.shape[1]
        matriz_tau = np.zeros((n_estacoes, n_estacoes))
        
        for i in range(n_estacoes):
            for j in range(i, n_estacoes):
                tau, _ = self.calcular_tau_kendall(dados_estacoes[:, i], dados_estacoes[:, j])
                matriz_tau[i, j] = tau
                matriz_tau[j, i] = tau
        
        return matriz_tau

    def gerar_amostras_copula(self, n_amostras, parametros, familia=None):
        """Gera amostras da cópula ajustada."""
        if familia is None:
            familia = parametros.get("familia", "gaussiana")
        
        if familia == "gaussiana":
            rho = parametros["rho"]
            cov = [[1, rho], [rho, 1]]
            z = np.random.multivariate_normal([0, 0], cov, n_amostras)
            u = stats.norm.cdf(z)
            return u[:, 0], u[:, 1]
        
        elif familia == "clayton":
            theta = parametros["theta"]
            v1 = np.random.uniform(size=n_amostras)
            v2 = np.random.uniform(size=n_amostras)
            u1 = v1
            u2 = (u1**(-theta) * (v2**(-theta/(1+theta)) - 1) + 1)**(-1/theta)
            return u1, u2
        
        return np.random.uniform(size=n_amostras), np.random.uniform(size=n_amostras)
