# -*- coding: utf-8 -*-
"""
Módulo 26 - Análise Wavelet
Autor: Luiz Tiago Wilcke
Descrição: Análise wavelet para identificação de ciclos multi-escala
"""

import numpy as np
import pywt
from logger_sistema import configurar_logger

logger = configurar_logger("AnaliseWavelets")


class AnaliseWavelets:
    """Análise wavelet para séries de precipitação."""

    def transformada_wavelet_continua(self, serie, escalas=None, wavelet="morl"):
        """
        CWT: W(a,b) = (1/√a) · ∫ x(t) · ψ*((t-b)/a) dt
        """
        serie = np.asarray(serie)
        serie = serie[~np.isnan(serie)]
        if escalas is None:
            escalas = np.arange(1, min(len(serie) // 2, 256))
        coeficientes, frequencias = pywt.cwt(serie, escalas, wavelet)
        potencia = np.abs(coeficientes) ** 2
        return {"coeficientes": coeficientes, "frequencias": frequencias,
                "potencia": potencia, "escalas": escalas}

    def transformada_wavelet_discreta(self, serie, wavelet="db4", nivel=None):
        """DWT: decomposição em aproximações e detalhes."""
        serie = np.asarray(serie)
        serie = serie[~np.isnan(serie)]
        if nivel is None:
            nivel = min(pywt.dwt_max_level(len(serie), wavelet), 8)
        coeficientes = pywt.wavedec(serie, wavelet, level=nivel)
        return {"aproximacao": coeficientes[0],
                "detalhes": coeficientes[1:], "nivel": nivel, "wavelet": wavelet}

    def espectro_potencia_wavelet(self, serie, escalas=None):
        """Calcula espectro de potência wavelet médio."""
        resultado = self.transformada_wavelet_continua(serie, escalas)
        potencia_media = resultado["potencia"].mean(axis=1)
        periodos = 1.0 / resultado["frequencias"]
        return {"periodos": periodos, "potencia": potencia_media,
                "potencia_2d": resultado["potencia"]}

    def reconstruir_sinal(self, coeficientes_dwt, wavelet="db4"):
        """Reconstrói sinal a partir dos coeficientes DWT."""
        return pywt.waverec(coeficientes_dwt, wavelet)

    def filtrar_por_escala(self, serie, wavelet="db4", manter_escalas="baixa"):
        """Filtra série mantendo apenas escalas selecionadas."""
        resultado = self.transformada_wavelet_discreta(serie, wavelet)
        coefs = [resultado["aproximacao"]] + list(resultado["detalhes"])
        
        if manter_escalas == "baixa":
            for i in range(1, len(coefs)):
                coefs[i] = np.zeros_like(coefs[i])
        elif manter_escalas == "alta":
            coefs[0] = np.zeros_like(coefs[0])
        
        return pywt.waverec(coefs, wavelet)[:len(serie)]

    def detectar_periodos_dominantes(self, serie, n_periodos=5):
        """Identifica períodos dominantes no espectro wavelet."""
        resultado = self.espectro_potencia_wavelet(serie)
        indices = np.argsort(resultado["potencia"])[::-1][:n_periodos]
        periodos_dominantes = resultado["periodos"][indices]
        potencias_dominantes = resultado["potencia"][indices]
        
        logger.info(f"Períodos dominantes: {np.round(periodos_dominantes, 1)}")
        return periodos_dominantes, potencias_dominantes
