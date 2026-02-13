# -*- coding: utf-8 -*-
"""
Módulo 17 - Dinâmica de Umidade
Autor: Luiz Tiago Wilcke
Descrição: Transporte de umidade, equação de advecção-difusão

    ∂q/∂t + u·∂q/∂x + v·∂q/∂y + w·∂q/∂z = K∇²q + E - C
    
    E = evaporação, C = condensação
"""

import numpy as np
from configuracao import CONSTANTES_FISICAS, PARAMETROS_MODELO
from logger_sistema import configurar_logger

logger = configurar_logger("DinamicaUmidade")


class DinamicaUmidade:
    """Modela o transporte e transformação de umidade na atmosfera."""

    def __init__(self):
        self.L_v = CONSTANTES_FISICAS["calor_latente_vaporizacao"]
        self.R_v = CONSTANTES_FISICAS["constante_gas_vapor"]
        self.c_p = CONSTANTES_FISICAS["calor_especifico_pressao"]
        self.epsilon = 0.622
        self.dx = PARAMETROS_MODELO["resolucao_x_km"] * 1000
        self.dy = PARAMETROS_MODELO["resolucao_y_km"] * 1000
        self.K_h = PARAMETROS_MODELO["coeficiente_difusao_horizontal"]

    def calcular_evaporacao_penman_monteith(self, radiacao_liquida, temperatura_celsius,
                                            velocidade_vento, umidade_relativa, pressao_hpa=1013.25):
        """
        Evapotranspiração pela equação de Penman-Monteith (FAO-56):
        
        ET₀ = [0.408·Δ·(Rn-G) + γ·(900/(T+273))·u₂·(es-ea)] / [Δ + γ·(1+0.34·u₂)]
        
        Parâmetros:
            radiacao_liquida: Radiação líquida (MJ/m²/dia)
            temperatura_celsius: Temperatura média (°C)
            velocidade_vento: Velocidade do vento a 2m (m/s)
            umidade_relativa: Umidade relativa (%)
            pressao_hpa: Pressão atmosférica (hPa)
        
        Retorna:
            ET₀ em mm/dia
        """
        T = np.asarray(temperatura_celsius, dtype=float)
        Rn = np.asarray(radiacao_liquida, dtype=float)
        u2 = np.asarray(velocidade_vento, dtype=float)
        RH = np.asarray(umidade_relativa, dtype=float)
        P = np.asarray(pressao_hpa, dtype=float)
        
        # Pressão de saturação de vapor (kPa)
        es = 0.6108 * np.exp(17.27 * T / (T + 237.3))
        
        # Pressão de vapor real
        ea = es * RH / 100.0
        
        # Inclinação da curva de pressão de vapor (Δ)
        delta = 4098 * es / (T + 237.3)**2
        
        # Constante psicrométrica (γ)
        gamma = 0.665e-3 * P / 10.0  # converter hPa para kPa
        
        # Fluxo de calor do solo (G ≈ 0 para dados diários)
        G = 0
        
        # Penman-Monteith
        numerador = 0.408 * delta * (Rn - G) + gamma * (900.0 / (T + 273)) * u2 * (es - ea)
        denominador = delta + gamma * (1 + 0.34 * u2)
        
        ET0 = np.maximum(numerador / denominador, 0)
        
        return ET0

    def calcular_condensacao(self, q, q_saturacao, tau_condensacao=3600):
        """
        Calcula a taxa de condensação:
        
        C = max(0, (q - q_sat) / τ)
        
        onde τ é o tempo de relaxação para a condensação.
        """
        excesso = q - q_saturacao
        condensacao = np.maximum(excesso, 0) / tau_condensacao
        return condensacao

    def resolver_adveccao_difusao_2d(self, q, u, v, fontes, sumidouros, dt, n_passos=1):
        """
        Resolve a equação de advecção-difusão 2D para umidade:
        
        ∂q/∂t = -u·∂q/∂x - v·∂q/∂y + K·∇²q + S - P
        
        Usa esquema Lax-Wendroff para advecção.
        """
        q_atual = q.copy()
        
        for _ in range(n_passos):
            # Advecção (upwind)
            dq_dx = np.zeros_like(q_atual)
            dq_dy = np.zeros_like(q_atual)
            
            # Upwind em x
            dq_dx[:, 1:-1] = np.where(
                u[:, 1:-1] > 0,
                (q_atual[:, 1:-1] - q_atual[:, :-2]) / self.dx,
                (q_atual[:, 2:] - q_atual[:, 1:-1]) / self.dx
            )
            
            # Upwind em y
            dq_dy[1:-1, :] = np.where(
                v[1:-1, :] > 0,
                (q_atual[1:-1, :] - q_atual[:-2, :]) / self.dy,
                (q_atual[2:, :] - q_atual[1:-1, :]) / self.dy
            )
            
            adveccao = u * dq_dx + v * dq_dy
            
            # Difusão
            d2q_dx2 = np.zeros_like(q_atual)
            d2q_dy2 = np.zeros_like(q_atual)
            d2q_dx2[:, 1:-1] = (q_atual[:, 2:] - 2*q_atual[:, 1:-1] + q_atual[:, :-2]) / self.dx**2
            d2q_dy2[1:-1, :] = (q_atual[2:, :] - 2*q_atual[1:-1, :] + q_atual[:-2, :]) / self.dy**2
            difusao = self.K_h * (d2q_dx2 + d2q_dy2)
            
            # Atualização
            q_atual = q_atual + dt * (-adveccao + difusao + fontes - sumidouros)
            q_atual = np.maximum(q_atual, 0)
            
            # Condições de contorno (Neumann)
            q_atual[0, :] = q_atual[1, :]
            q_atual[-1, :] = q_atual[-2, :]
            q_atual[:, 0] = q_atual[:, 1]
            q_atual[:, -1] = q_atual[:, -2]
        
        return q_atual

    def calcular_precipitacao_potencial(self, convergencia_umidade, agua_precipitavel, omega):
        """
        Estima a precipitação potencial combinando:
        1. Convergência de umidade
        2. Água precipitável
        3. Velocidade vertical (omega negativo = ascendência)
        
        P_pot = max(0, -ω · q_int · f_eficiencia)
        """
        # Eficiência de precipitação (0 a 1)
        eficiencia = np.clip(convergencia_umidade / np.abs(convergencia_umidade).max(), 0, 1) \
            if np.abs(convergencia_umidade).max() > 0 else np.ones_like(convergencia_umidade) * 0.3
        
        # omega negativo = ar subindo = favorável
        omega_fator = np.clip(-omega / (np.abs(omega).max() + 1e-10), 0, 1)
        
        # Precipitação potencial (mm/h)
        precip = agua_precipitavel * eficiencia * omega_fator * 0.1
        
        return np.maximum(precip, 0)
