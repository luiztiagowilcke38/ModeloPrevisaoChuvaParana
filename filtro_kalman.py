# -*- coding: utf-8 -*-
"""
Módulo 35 - Filtro de Kalman
Autor: Luiz Tiago Wilcke
Descrição: Filtro de Kalman para assimilação de dados meteorológicos

    Predição:
    x̂ₖ|ₖ₋₁ = F·x̂ₖ₋₁|ₖ₋₁
    Pₖ|ₖ₋₁ = F·Pₖ₋₁|ₖ₋₁·Fᵀ + Q
    
    Atualização:
    Kₖ = Pₖ|ₖ₋₁·Hᵀ·(H·Pₖ|ₖ₋₁·Hᵀ + R)⁻¹
    x̂ₖ|ₖ = x̂ₖ|ₖ₋₁ + Kₖ·(zₖ - H·x̂ₖ|ₖ₋₁)
    Pₖ|ₖ = (I - Kₖ·H)·Pₖ|ₖ₋₁
"""

import numpy as np
from configuracao import PARAMETROS_KALMAN
from logger_sistema import configurar_logger

logger = configurar_logger("FiltroKalman")


class FiltroKalman:
    """Filtro de Kalman para assimilação de dados."""

    def __init__(self, n_estados, n_observacoes):
        self.n = n_estados
        self.m = n_observacoes
        
        # Estado
        self.x = np.zeros(n_estados)
        self.P = np.eye(n_estados) * PARAMETROS_KALMAN["covariancia_inicial"]
        
        # Modelo
        self.F = np.eye(n_estados)  # Transição
        self.H = np.eye(n_observacoes, n_estados)  # Observação
        self.Q = np.eye(n_estados) * PARAMETROS_KALMAN["ruido_processo"]
        self.R = np.eye(n_observacoes) * PARAMETROS_KALMAN["ruido_observacao"]

    def configurar(self, F=None, H=None, Q=None, R=None):
        """Configura as matrizes do filtro."""
        if F is not None: self.F = np.asarray(F)
        if H is not None: self.H = np.asarray(H)
        if Q is not None: self.Q = np.asarray(Q)
        if R is not None: self.R = np.asarray(R)

    def predizer(self):
        """Etapa de predição."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x.copy(), self.P.copy()

    def atualizar(self, z):
        """Etapa de atualização com observação z."""
        z = np.asarray(z)
        inovacao = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        self.x = self.x + K @ inovacao
        self.P = (np.eye(self.n) - K @ self.H) @ self.P
        
        # Log-verossimilhança da inovação
        log_lik = -0.5 * (np.log(np.linalg.det(S)) + inovacao @ np.linalg.inv(S) @ inovacao + self.m * np.log(2*np.pi))
        
        return self.x.copy(), self.P.copy(), K, log_lik

    def filtrar(self, observacoes):
        """Aplica filtro de Kalman a toda a série de observações."""
        n_obs = len(observacoes)
        estados = np.zeros((n_obs, self.n))
        covariancias = np.zeros((n_obs, self.n, self.n))
        log_lik_total = 0
        
        for t in range(n_obs):
            self.predizer()
            
            z = np.asarray(observacoes[t])
            if z.ndim == 0:
                z = z.reshape(1)
            
            if np.any(np.isnan(z)):
                estados[t] = self.x
                covariancias[t] = self.P
            else:
                self.x, self.P, _, log_lik = self.atualizar(z)
                estados[t] = self.x
                covariancias[t] = self.P
                log_lik_total += log_lik
        
        logger.info(f"Filtro Kalman aplicado: {n_obs} observações, log-lik={log_lik_total:.2f}")
        return {"estados": estados, "covariancias": covariancias, "log_verossimilhanca": log_lik_total}

    def suavizar_rts(self, estados_filtrados, covariancias_filtradas):
        """
        Suavizador Rauch-Tung-Striebel (RTS).
        Corrige estados usando informação futura.
        """
        n_obs = len(estados_filtrados)
        estados_suavizados = estados_filtrados.copy()
        covariancias_suavizadas = covariancias_filtradas.copy()
        
        for t in range(n_obs - 2, -1, -1):
            P_pred = self.F @ covariancias_filtradas[t] @ self.F.T + self.Q
            J = covariancias_filtradas[t] @ self.F.T @ np.linalg.inv(P_pred)
            
            estados_suavizados[t] = estados_filtrados[t] + J @ (estados_suavizados[t+1] - self.F @ estados_filtrados[t])
            covariancias_suavizadas[t] = covariancias_filtradas[t] + J @ (covariancias_suavizadas[t+1] - P_pred) @ J.T
        
        return {"estados": estados_suavizados, "covariancias": covariancias_suavizadas}

    def filtro_kalman_extendido(self, f_transicao, h_observacao, jacobiano_F, jacobiano_H, observacao):
        """
        Filtro de Kalman Estendido (EKF) para sistemas não-lineares.
        """
        # Predição
        x_pred = f_transicao(self.x)
        F_jacobiano = jacobiano_F(self.x)
        P_pred = F_jacobiano @ self.P @ F_jacobiano.T + self.Q
        
        # Atualização
        z_pred = h_observacao(x_pred)
        H_jacobiano = jacobiano_H(x_pred)
        
        inovacao = observacao - z_pred
        S = H_jacobiano @ P_pred @ H_jacobiano.T + self.R
        K = P_pred @ H_jacobiano.T @ np.linalg.inv(S)
        
        self.x = x_pred + K @ inovacao
        self.P = (np.eye(self.n) - K @ H_jacobiano) @ P_pred
        
        return self.x.copy(), self.P.copy()
