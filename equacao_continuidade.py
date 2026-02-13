# -*- coding: utf-8 -*-
"""
Módulo 15 - Equação da Continuidade
Autor: Luiz Tiago Wilcke
Descrição: Equação da continuidade de massa e conservação de umidade

    ∂ρ/∂t + ∇·(ρV) = 0    (conservação de massa)
    ∂q/∂t + V·∇q = S - P   (conservação de umidade)
    
onde q é a razão de mistura, S é a fonte (evaporação), P é o sumidouro (precipitação)
"""

import numpy as np

from configuracao import CONSTANTES_FISICAS, PARAMETROS_MODELO
from logger_sistema import configurar_logger

logger = configurar_logger("EquacaoContinuidade")


class EquacaoContinuidade:
    """Resolve a equação da continuidade de massa e umidade."""

    def __init__(self):
        self.dx = PARAMETROS_MODELO["resolucao_x_km"] * 1000
        self.dy = PARAMETROS_MODELO["resolucao_y_km"] * 1000
        self.g = CONSTANTES_FISICAS["gravidade"]
        self.rho_ref = CONSTANTES_FISICAS["densidade_ar_nivel_mar"]

    def calcular_divergencia_massa(self, rho, u, v):
        """
        Calcula ∂(ρu)/∂x + ∂(ρv)/∂y usando diferenças centradas.
        """
        fluxo_x = rho * u
        fluxo_y = rho * v
        
        div_x = np.gradient(fluxo_x, self.dx, axis=1)
        div_y = np.gradient(fluxo_y, self.dy, axis=0)
        
        return div_x + div_y

    def calcular_velocidade_vertical_omega(self, u, v, pressao_niveis):
        """
        Calcula a velocidade vertical (ω) pela equação da continuidade:
        ω = -∫(∂u/∂x + ∂v/∂y)dp  (coordenadas de pressão)
        
        ω > 0 → subsidência (ar descendo)
        ω < 0 → ascendência (ar subindo) → favorável à chuva
        """
        divergencia = np.gradient(u, self.dx, axis=1) + np.gradient(v, self.dy, axis=0)
        
        # Integração vertical (trapezoidal)
        dp = np.gradient(pressao_niveis)
        omega = np.zeros_like(u)
        
        if u.ndim == 3:  # 3D: níveis x lat x lon
            for k in range(1, len(pressao_niveis)):
                omega[k] = omega[k-1] - divergencia[k] * dp[k]
        else:  # 2D: apenas um nível
            omega = -divergencia * np.mean(dp)
        
        return omega

    def resolver_transporte_umidade(self, q, u, v, fonte_evaporacao, sumidouro_precipitacao, dt):
        """
        Resolve a equação de transporte de umidade:
        
        ∂q/∂t = -u·∂q/∂x - v·∂q/∂y + E - P + K·∇²q
        
        Parâmetros:
            q: campo de umidade específica (kg/kg)
            u, v: campos de vento (m/s)
            fonte_evaporacao: taxa de evaporação (kg/kg/s)
            sumidouro_precipitacao: taxa de precipitação (kg/kg/s)
            dt: passo de tempo (s)
        """
        K_difusao = PARAMETROS_MODELO["coeficiente_difusao_horizontal"]
        
        # Advecção (upwind)
        dq_dx = np.gradient(q, self.dx, axis=1)
        dq_dy = np.gradient(q, self.dy, axis=0)
        adveccao = u * dq_dx + v * dq_dy
        
        # Difusão (Laplaciano)
        d2q_dx2 = np.gradient(dq_dx, self.dx, axis=1)
        d2q_dy2 = np.gradient(dq_dy, self.dy, axis=0)
        difusao = K_difusao * (d2q_dx2 + d2q_dy2)
        
        # Tendência
        dq_dt = -adveccao + difusao + fonte_evaporacao - sumidouro_precipitacao
        
        # Avançar no tempo
        q_novo = q + dt * dq_dt
        
        # Garantir valores físicos
        q_novo = np.maximum(q_novo, 0)
        
        return q_novo

    def calcular_convergencia_umidade(self, q, u, v):
        """
        Calcula a convergência de fluxo de umidade:
        
        C_q = -∇·(q·V) = -(∂(qu)/∂x + ∂(qv)/∂y)
        
        C_q > 0 → convergência → favorável à precipitação
        C_q < 0 → divergência → subsidência, tempo seco
        """
        fluxo_qu = q * u
        fluxo_qv = q * v
        
        div_qu = np.gradient(fluxo_qu, self.dx, axis=1)
        div_qv = np.gradient(fluxo_qv, self.dy, axis=0)
        
        convergencia = -(div_qu + div_qv)
        return convergencia

    def calcular_agua_precipitavel(self, perfil_q, perfil_pressao):
        """
        Calcula a água precipitável (PW):
        
        PW = (1/g) · ∫q·dp
        
        Integra a umidade específica em toda a coluna atmosférica.
        
        Parâmetros:
            perfil_q: perfil vertical de umidade específica
            perfil_pressao: perfil vertical de pressão (Pa)
        
        Retorna:
            PW em kg/m² (equivalente a mm de precipitação)
        """
        return (1.0 / self.g) * np.trapz(perfil_q, perfil_pressao)

    def calcular_fluxo_umidade_integrado(self, q_perfil, u_perfil, v_perfil, pressao_niveis):
        """
        Calcula o fluxo de umidade integrado verticalmente (IVT):
        
        IVT_u = (1/g) · ∫q·u·dp
        IVT_v = (1/g) · ∫q·v·dp
        |IVT| = √(IVT_u² + IVT_v²)
        
        IVT alto (>250 kg/m/s) → rios atmosféricos → chuvas intensas
        """
        ivt_u = (1.0 / self.g) * np.trapz(q_perfil * u_perfil, pressao_niveis, axis=0)
        ivt_v = (1.0 / self.g) * np.trapz(q_perfil * v_perfil, pressao_niveis, axis=0)
        ivt_magnitude = np.sqrt(ivt_u**2 + ivt_v**2)
        
        return ivt_u, ivt_v, ivt_magnitude
