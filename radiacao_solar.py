# -*- coding: utf-8 -*-
"""
Módulo 21 - Radiação Solar e Balanço Energético
Autor: Luiz Tiago Wilcke
Descrição: Modelo de radiação solar e balanço energético da superfície
"""

import numpy as np
from configuracao import CONSTANTES_FISICAS, PARAMETROS_MODELO
from logger_sistema import configurar_logger

logger = configurar_logger("RadiacaoSolar")


class RadiacaoSolar:
    """Modelo de radiação solar e balanço energético."""

    def __init__(self):
        self.sigma = CONSTANTES_FISICAS["constante_stefan_boltzmann"]
        self.albedo = PARAMETROS_MODELO["albedo_superficie"]
        self.emissividade = PARAMETROS_MODELO["emissividade_superficie"]
        self.S0 = 1361  # W/m² - constante solar

    def calcular_radiacao_topo_atmosfera(self, dia_ano, latitude_graus):
        """
        Radiação solar no topo da atmosfera:
        
        S = S₀ · (d₀/d)² · cos(θ_z)
        
        θ_z = arccos(sin(φ)·sin(δ) + cos(φ)·cos(δ)·cos(h))
        """
        lat = np.radians(latitude_graus)
        
        # Declinação solar
        declinacao = np.radians(23.45 * np.sin(np.radians(360 * (284 + dia_ano) / 365)))
        
        # Fator de distância
        fator_dist = 1 + 0.033 * np.cos(2 * np.pi * dia_ano / 365)
        
        # Ângulo horário do nascer/pôr do sol
        cos_ws = -np.tan(lat) * np.tan(declinacao)
        cos_ws = np.clip(cos_ws, -1, 1)
        ws = np.arccos(cos_ws)
        
        # Radiação diária integrada (MJ/m²/dia)
        R_a = (24 * 60 / np.pi) * self.S0 * fator_dist * (
            ws * np.sin(lat) * np.sin(declinacao) +
            np.cos(lat) * np.cos(declinacao) * np.sin(ws)
        ) / 1e6
        
        return max(R_a, 0)

    def calcular_radiacao_liquida(self, R_solar, T_superficie, T_ar, umidade_relativa,
                                   cobertura_nuvens=0.5):
        """
        Balanço de radiação líquida:
        
        Rn = (1-α)·Rs↓ - Rl↑ + Rl↓
        
        Rs↓: radiação solar incidente
        Rl↑ = ε·σ·Ts⁴ (onda longa emitida)
        Rl↓ = ε_a·σ·Ta⁴ (onda longa atmosférica)
        """
        T_s_K = T_superficie + 273.15
        T_a_K = T_ar + 273.15
        
        # Radiação de onda curta líquida
        Rns = (1 - self.albedo) * R_solar
        
        # Emissividade atmosférica (Brutsaert)
        ea = 6.112 * np.exp(17.67 * T_ar / (T_ar + 243.5)) * umidade_relativa / 100
        emissividade_atm = 1.24 * (ea / T_a_K) ** (1/7)
        
        # Correção por nuvens
        emissividade_atm = emissividade_atm * (1 - 0.84 * cobertura_nuvens) + 0.84 * cobertura_nuvens
        
        # Radiação de onda longa líquida
        Rl_up = self.emissividade * self.sigma * T_s_K**4
        Rl_down = emissividade_atm * self.sigma * T_a_K**4
        Rnl = Rl_down - Rl_up
        
        Rn = Rns + Rnl
        return Rn

    def calcular_balanco_energetico(self, Rn, G=None):
        """
        Balanço energético da superfície:
        Rn = H + LE + G
        
        H: fluxo de calor sensível
        LE: fluxo de calor latente
        G: fluxo de calor no solo (≈ 0.1·Rn diurno)
        """
        if G is None:
            G = 0.1 * Rn
        
        energia_disponivel = Rn - G
        return energia_disponivel, G

    def calcular_insolacao(self, dia_ano, latitude_graus):
        """
        Calcula a duração astronômica do dia (horas de sol possíveis):
        N = (2/15) · arccos(-tan(φ)·tan(δ))
        """
        lat = np.radians(latitude_graus)
        decl = np.radians(23.45 * np.sin(np.radians(360 * (284 + dia_ano) / 365)))
        
        cos_ws = -np.tan(lat) * np.tan(decl)
        cos_ws = np.clip(cos_ws, -1, 1)
        ws = np.arccos(cos_ws)
        
        return 2 * np.degrees(ws) / 15

    def estimar_cobertura_nuvens(self, radiacao_medida, radiacao_ceu_claro):
        """
        Estima cobertura de nuvens pela razão de radiação:
        n/N ≈ 1 - Rs/Rs0
        """
        if radiacao_ceu_claro <= 0:
            return 0.5  # fallback
        razao = np.clip(radiacao_medida / radiacao_ceu_claro, 0, 1)
        return 1 - razao
