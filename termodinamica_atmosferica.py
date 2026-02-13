# -*- coding: utf-8 -*-
"""
Módulo 16 - Termodinâmica Atmosférica
Autor: Luiz Tiago Wilcke
Descrição: Equações termodinâmicas: Clausius-Clapeyron, CAPE, CIN, perfil adiabático

    Equação de Clausius-Clapeyron:
    des/dT = L·es / (Rv·T²)
    
    CAPE = ∫[LFC→EL] g·(Tv_parcela - Tv_ambiente) / Tv_ambiente · dz
    CIN  = ∫[sup→LFC] g·(Tv_ambiente - Tv_parcela) / Tv_ambiente · dz
"""

import numpy as np
from configuracao import CONSTANTES_FISICAS
from logger_sistema import configurar_logger

logger = configurar_logger("TermodinamicaAtmosferica")


class TermodinamicaAtmosferica:
    """Cálculos termodinâmicos para a atmosfera."""

    def __init__(self):
        self.g = CONSTANTES_FISICAS["gravidade"]
        self.R_d = CONSTANTES_FISICAS["constante_gas_seco"]
        self.R_v = CONSTANTES_FISICAS["constante_gas_vapor"]
        self.c_p = CONSTANTES_FISICAS["calor_especifico_pressao"]
        self.L_v = CONSTANTES_FISICAS["calor_latente_vaporizacao"]
        self.p_ref = CONSTANTES_FISICAS["pressao_referencia"]
        self.epsilon = self.R_d / self.R_v  # ≈ 0.622

    def pressao_saturacao_clausius_clapeyron(self, temperatura_celsius):
        """
        Equação de Clausius-Clapeyron integrada (equação de Bolton):
        
        es(T) = 6.112 · exp(17.67·T / (T + 243.5))    [hPa]
        
        Derivação: des/dT = (L_v · es) / (R_v · T²)
        """
        T = np.asarray(temperatura_celsius, dtype=float)
        return 6.112 * np.exp(17.67 * T / (T + 243.5))

    def temperatura_ponto_orvalho(self, temperatura_celsius, umidade_relativa):
        """
        Calcula o ponto de orvalho usando a fórmula de Magnus:
        
        Td = (243.5 · α) / (17.67 - α)
        α = (17.67·T)/(243.5+T) + ln(RH/100)
        """
        T = np.asarray(temperatura_celsius, dtype=float)
        RH = np.asarray(umidade_relativa, dtype=float)
        RH = np.clip(RH, 1, 100)
        
        alpha = (17.67 * T) / (243.5 + T) + np.log(RH / 100.0)
        Td = (243.5 * alpha) / (17.67 - alpha)
        return Td

    def razao_mistura_saturacao(self, temperatura_celsius, pressao_hpa):
        """
        Razão de mistura na saturação:
        ws = ε · es / (p - es)
        """
        es = self.pressao_saturacao_clausius_clapeyron(temperatura_celsius)
        p = np.asarray(pressao_hpa, dtype=float)
        return self.epsilon * es / (p - es)

    def temperatura_potencial(self, temperatura_celsius, pressao_hpa):
        """
        Temperatura potencial: θ = T · (p₀/p)^(R_d/c_p)
        """
        T_K = np.asarray(temperatura_celsius) + 273.15
        p = np.asarray(pressao_hpa, dtype=float)
        return T_K * (1000.0 / p) ** (self.R_d / self.c_p)

    def temperatura_potencial_equivalente(self, T_celsius, pressao_hpa, umidade_relativa):
        """
        Temperatura potencial equivalente (θe):
        
        θe = θ · exp(L_v · ws / (c_p · T_LCL))
        
        Conservada em processos adiabáticos saturados.
        Alta θe → ar quente e úmido → potencial convectivo.
        """
        T_K = np.asarray(T_celsius) + 273.15
        theta = self.temperatura_potencial(T_celsius, pressao_hpa)
        ws = self.razao_mistura_saturacao(T_celsius, pressao_hpa)
        
        theta_e = theta * np.exp(self.L_v * ws / (self.c_p * T_K))
        return theta_e

    def taxa_lapse_rate_seco(self):
        """
        Taxa de resfriamento adiabático seco: Γd = g/cp ≈ 9.8 °C/km
        """
        return self.g / self.c_p * 1000  # °C/km

    def taxa_lapse_rate_umido(self, temperatura_celsius, pressao_hpa):
        """
        Taxa de resfriamento adiabático úmido (saturado):
        
        Γm = Γd · [1 + (L_v·ws)/(R_d·T)] / [1 + (ε·L_v²·ws)/(c_p·R_d·T²)]
        
        Varia com temperatura e pressão (≈4-7 °C/km).
        """
        T_K = np.asarray(temperatura_celsius) + 273.15
        ws = self.razao_mistura_saturacao(temperatura_celsius, pressao_hpa)
        gamma_d = self.g / self.c_p
        
        numerador = 1 + (self.L_v * ws) / (self.R_d * T_K)
        denominador = 1 + (self.epsilon * self.L_v**2 * ws) / (self.c_p * self.R_d * T_K**2)
        
        return gamma_d * numerador / denominador * 1000  # °C/km

    def calcular_LCL(self, T_superficie_celsius, Td_superficie_celsius, pressao_superficie_hpa):
        """
        Calcula o Nível de Condensação por Levantamento (LCL):
        
        z_LCL ≈ 125 · (T - Td)    [metros]
        T_LCL = Td - (0.001296 · Td + 0.1963) · (T - Td)
        
        Retorna (pressão_LCL_hpa, temperatura_LCL_celsius, altura_LCL_m)
        """
        T = T_superficie_celsius
        Td = Td_superficie_celsius
        p_sup = pressao_superficie_hpa
        
        # Altura (Espy)
        z_lcl = 125.0 * (T - Td)
        
        # Temperatura no LCL
        T_lcl = Td - (0.001296 * Td + 0.1963) * (T - Td)
        
        # Pressão no LCL (barométrica)
        T_K = T + 273.15
        p_lcl = p_sup * (1 - 0.0065 * z_lcl / T_K) ** (self.g / (self.R_d * 0.0065))
        
        return p_lcl, T_lcl, z_lcl

    def calcular_CAPE_CIN(self, T_ambiente, T_parcela, altitudes):
        """
        Calcula CAPE e CIN:
        
        CAPE = ∫[LFC→EL] g · (Tv_p - Tv_a) / Tv_a · dz
        CIN  = ∫[sup→LFC] g · (Tv_a - Tv_p) / Tv_a · dz
        
        CAPE > 0 → Instabilidade convectiva
        CAPE > 1000 J/kg → Convecção forte
        CAPE > 2500 J/kg → Convecção severa
        
        CIN < -50 J/kg → Inibição significativa
        """
        T_a = np.asarray(T_ambiente) + 273.15
        T_p = np.asarray(T_parcela) + 273.15
        z = np.asarray(altitudes)
        
        buoyancy = self.g * (T_p - T_a) / T_a
        
        CAPE = 0.0
        CIN = 0.0
        
        for i in range(len(z) - 1):
            dz = z[i+1] - z[i]
            b_medio = 0.5 * (buoyancy[i] + buoyancy[i+1])
            
            if b_medio > 0:
                CAPE += b_medio * dz
            else:
                CIN += b_medio * dz
        
        return CAPE, CIN

    def classificar_instabilidade(self, CAPE, CIN):
        """Classifica a instabilidade convectiva."""
        if CAPE < 300:
            classe_cape = "Estável"
        elif CAPE < 1000:
            classe_cape = "Marginalmente Instável"
        elif CAPE < 2500:
            classe_cape = "Moderadamente Instável"
        elif CAPE < 3500:
            classe_cape = "Muito Instável"
        else:
            classe_cape = "Extremamente Instável"
        
        if CIN > -50:
            classe_cin = "Fraca Inibição"
        elif CIN > -200:
            classe_cin = "Moderada Inibição"
        else:
            classe_cin = "Forte Inibição"
        
        return classe_cape, classe_cin

    def calcular_indice_lifted(self, T_500hPa, T_parcela_500hPa):
        """
        Lifted Index (LI) = T_ambiente(500hPa) - T_parcela(500hPa)
        
        LI > 0 → Estável
        -3 < LI < 0 → Marginalmente instável
        -6 < LI < -3 → Muito instável  
        LI < -6 → Extremamente instável
        """
        return T_500hPa - T_parcela_500hPa

    def calcular_indice_K(self, T_850, T_500, Td_850, Td_700, T_700):
        """
        Índice K = (T850 - T500) + Td850 - (T700 - Td700)
        
        K > 30 → Alta probabilidade de tempestades
        K > 40 → Muito alta probabilidade
        """
        return (T_850 - T_500) + Td_850 - (T_700 - Td_700)

    def calcular_perfil_adiabatico(self, T_base_celsius, p_base_hpa, p_topo_hpa, n_niveis=50):
        """Gera perfil adiabático seco e úmido."""
        pressoes = np.linspace(p_base_hpa, p_topo_hpa, n_niveis)
        T_seco = np.zeros(n_niveis)
        T_umido = np.zeros(n_niveis)
        
        T_seco[0] = T_base_celsius
        T_umido[0] = T_base_celsius
        
        for i in range(1, n_niveis):
            dp = pressoes[i] - pressoes[i-1]
            T_K = T_seco[i-1] + 273.15
            dT_seco = (self.R_d * T_K) / (self.c_p * pressoes[i-1]) * dp
            T_seco[i] = T_seco[i-1] + dT_seco
            
            gamma_m = self.taxa_lapse_rate_umido(T_umido[i-1], pressoes[i-1])
            dz = -(self.R_d * (T_umido[i-1] + 273.15)) / (self.g * pressoes[i-1]) * dp * 100
            T_umido[i] = T_umido[i-1] - gamma_m * dz / 1000
        
        return pressoes, T_seco, T_umido
