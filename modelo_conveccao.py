# -*- coding: utf-8 -*-
"""
Módulo 18 - Modelo de Convecção
Autor: Luiz Tiago Wilcke
Descrição: Modelo de convecção profunda com parametrização de nuvens
           Esquema de Kain-Fritsch simplificado
"""

import numpy as np
from configuracao import CONSTANTES_FISICAS, PARAMETROS_MODELO
from logger_sistema import configurar_logger

logger = configurar_logger("ModeloConveccao")


class ModeloConveccao:
    """Parametrização de convecção profunda e formação de precipitação."""

    def __init__(self):
        self.g = CONSTANTES_FISICAS["gravidade"]
        self.L_v = CONSTANTES_FISICAS["calor_latente_vaporizacao"]
        self.c_p = CONSTANTES_FISICAS["calor_especifico_pressao"]
        self.raio_critico = PARAMETROS_MODELO["raio_critico_goticula"]
        self.CCN = PARAMETROS_MODELO["concentracao_nuvem_CCN"]
        self.eficiencia_coleta = PARAMETROS_MODELO["eficiencia_coleta"]

    def parametrizacao_convectiva(self, T_perfil, q_perfil, p_perfil, z_perfil):
        """
        Parametrização convectiva simplificada (tipo Kain-Fritsch).
        
        1. Testa se há CAPE suficiente para convecção
        2. Calcula fluxo de massa na corrente ascendente
        3. Estima produção de precipitação
        
        Retorna:
            precipitacao_convectiva: taxa de precipitação (mm/h)
            aquecimento_convectivo: perfil de aquecimento (K/s)
            umedecimento_convectivo: perfil de mudança de umidade (kg/kg/s)
        """
        n_niveis = len(T_perfil)
        T_K = np.asarray(T_perfil) + 273.15
        q = np.asarray(q_perfil)
        p = np.asarray(p_perfil) * 100  # hPa para Pa
        z = np.asarray(z_perfil)
        
        # Calcular CAPE
        CAPE, CIN = self._calcular_cape_simples(T_K, q, p, z)
        
        # Verificar gatilho
        if CAPE < 100 or CIN < -250:
            return 0, np.zeros(n_niveis), np.zeros(n_niveis)
        
        # Fluxo de massa na base da nuvem
        w_base = np.sqrt(2 * max(CAPE, 0))  # Velocidade na base
        rho_base = p[0] / (287.058 * T_K[0])
        M_base = rho_base * w_base * 0.01  # Fluxo de massa (kg/m²/s)
        
        # Perfil de fluxo de massa
        M_perfil = M_base * np.exp(-z / 8000)  # Decaimento exponencial
        
        # Aquecimento e umedecimento convectivo
        aquecimento = np.zeros(n_niveis)
        umedecimento = np.zeros(n_niveis)
        
        # Condensação e precipitação
        q_sat = self._q_saturacao(T_K, p)
        excesso_umidade = np.maximum(q - q_sat, 0)
        
        for k in range(n_niveis):
            if excesso_umidade[k] > 0:
                # Liberação de calor latente
                aquecimento[k] = self.L_v * excesso_umidade[k] * M_perfil[k] / self.c_p
                umedecimento[k] = -excesso_umidade[k] * M_perfil[k]
        
        # Precipitação convectiva total
        precipitacao = 0
        for k in range(n_niveis - 1):
            dz = z[k+1] - z[k]
            rho_k = p[k] / (287.058 * T_K[k])
            precipitacao += excesso_umidade[k] * rho_k * dz * self.eficiencia_coleta
        
        precipitacao_mmh = precipitacao * 3600  # kg/m²/s → mm/h
        
        return precipitacao_mmh, aquecimento, umedecimento

    def _calcular_cape_simples(self, T_K_ambiente, q, p, z):
        """Calcula CAPE e CIN de forma simplificada."""
        # Parcela adiabática a partir da superfície
        T_parcela = T_K_ambiente.copy()
        gamma_d = self.g / self.c_p  # ~0.0098 K/m
        
        CAPE = 0
        CIN = 0
        
        for k in range(1, len(z)):
            dz = z[k] - z[k-1]
            T_parcela[k] = T_parcela[k-1] - gamma_d * dz
            
            # Ajuste por liberação de calor latente se saturado
            q_sat = self._q_saturacao(T_parcela[k:k+1], p[k:k+1])[0]
            if q[k] > q_sat:
                T_parcela[k] += self.L_v * (q[k] - q_sat) / self.c_p
            
            buoyancy = self.g * (T_parcela[k] - T_K_ambiente[k]) / T_K_ambiente[k]
            
            if buoyancy > 0:
                CAPE += buoyancy * dz
            else:
                CIN += buoyancy * dz
        
        return CAPE, CIN

    def _q_saturacao(self, T_K, p_Pa):
        """Calcula umidade específica de saturação."""
        T_C = T_K - 273.15
        es = 611.2 * np.exp(17.67 * T_C / (T_C + 243.5))  # Pa
        return 0.622 * es / (p_Pa - 0.378 * es)

    def autoconversao_nuvem_chuva(self, conteudo_agua_nuvem, dt):
        """
        Autoconversão (Kessler): gotículas de nuvem → gotas de chuva
        
        dq_r/dt = max(0, α · (q_c - q_c_crit))
        
        onde α ≈ 0.001 s⁻¹ e q_c_crit ≈ 0.5 g/kg
        """
        alpha = 0.001  # taxa de autoconversão
        q_c_crit = 0.5e-3  # kg/kg
        
        taxa = np.maximum(alpha * (conteudo_agua_nuvem - q_c_crit), 0)
        return taxa * dt

    def coleta_acrescimo(self, q_chuva, q_nuvem, rho_ar):
        """
        Coleta/acréscimo: gotas de chuva coletam gotículas de nuvem
        
        dq_r/dt = E_c · q_c · q_r · ρ · (πN₀/ρ_w)^(1/8) · Γ(3.5)
        """
        if q_chuva <= 0 or q_nuvem <= 0:
            return 0
        
        N0 = 8e6  # parâmetro de distribuição de Marshall-Palmer
        rho_w = 1000  # kg/m³
        
        taxa = (self.eficiencia_coleta * q_nuvem * q_chuva * 
                rho_ar * (np.pi * N0 / rho_w)**0.125)
        
        return taxa

    def calcular_precipitacao_estratiforme(self, q_campo, T_campo, z_niveis, rho_campo):
        """
        Calcula precipitação estratiforme (larga escala).
        
        P_estratiforme = ∫ max(0, q - q_sat) · ρ · dz / τ
        """
        tau_precip = 3600  # tempo de relaxação (s)
        precipitacao = 0
        
        for k in range(len(z_niveis) - 1):
            T_K = T_campo[k] + 273.15
            p_Pa = rho_campo[k] * 287.058 * T_K
            q_sat = self._q_saturacao(np.array([T_K]), np.array([p_Pa]))[0]
            
            excesso = max(0, q_campo[k] - q_sat)
            dz = z_niveis[k+1] - z_niveis[k]
            precipitacao += excesso * rho_campo[k] * dz / tau_precip
        
        return precipitacao * 3600  # mm/h
