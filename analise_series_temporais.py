# -*- coding: utf-8 -*-
"""
Módulo 22 - Análise de Séries Temporais
Autor: Luiz Tiago Wilcke
Descrição: ARIMA, SARIMA, decomposição sazonal, testes de estacionariedade
"""

import numpy as np
import pandas as pd
from scipy import stats
from logger_sistema import configurar_logger

logger = configurar_logger("SeriesTemporais")


class AnaliseSeriesTemporais:
    """Análise avançada de séries temporais para precipitação."""

    def __init__(self):
        self.resultados = {}

    def decompor_serie(self, serie, periodo=365):
        """Decomposição aditiva: Y(t) = T(t) + S(t) + R(t)."""
        from statsmodels.tsa.seasonal import seasonal_decompose
        serie = pd.Series(serie).dropna()
        if len(serie) < 2 * periodo:
            periodo = min(30, len(serie) // 3)
        resultado = seasonal_decompose(serie, model="additive", period=max(periodo, 2))
        return {"tendencia": resultado.trend, "sazonal": resultado.seasonal,
                "residuo": resultado.resid, "observado": resultado.observed}

    def teste_adf(self, serie):
        """Teste Augmented Dickey-Fuller para estacionariedade."""
        from statsmodels.tsa.stattools import adfuller
        serie = np.asarray(serie)
        serie = serie[~np.isnan(serie)]
        resultado = adfuller(serie, autolag="AIC")
        return {"estatistica": resultado[0], "p_valor": resultado[1],
                "estacionaria": resultado[1] < 0.05, "valores_criticos": resultado[4]}

    def teste_kpss(self, serie):
        """Teste KPSS (estacionariedade como hipótese nula)."""
        from statsmodels.tsa.stattools import kpss
        serie = np.asarray(serie)
        serie = serie[~np.isnan(serie)]
        resultado = kpss(serie, regression="ct", nlags="auto")
        return {"estatistica": resultado[0], "p_valor": resultado[1],
                "estacionaria": resultado[1] > 0.05}

    def ajustar_arima(self, serie, ordem=(1, 1, 1)):
        """Ajusta modelo ARIMA."""
        from statsmodels.tsa.arima.model import ARIMA
        serie = pd.Series(serie).dropna()
        modelo = ARIMA(serie, order=ordem)
        resultado = modelo.fit()
        self.resultados["arima"] = resultado
        logger.info(f"ARIMA{ordem} ajustado: AIC={resultado.aic:.2f}")
        return resultado

    def ajustar_sarima(self, serie, ordem=(1, 1, 1), ordem_sazonal=(1, 1, 1, 12)):
        """Ajusta modelo SARIMA."""
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        serie = pd.Series(serie).dropna()
        modelo = SARIMAX(serie, order=ordem, seasonal_order=ordem_sazonal,
                        enforce_stationarity=False, enforce_invertibility=False)
        resultado = modelo.fit(disp=False, maxiter=200)
        self.resultados["sarima"] = resultado
        logger.info(f"SARIMA{ordem}x{ordem_sazonal} ajustado: AIC={resultado.aic:.2f}")
        return resultado

    def selecionar_melhor_arima(self, serie, max_p=3, max_d=2, max_q=3):
        """Seleção automática da melhor ordem ARIMA via AIC."""
        from statsmodels.tsa.arima.model import ARIMA
        serie = pd.Series(serie).dropna()
        melhor_aic = np.inf
        melhor_ordem = (0, 0, 0)
        
        for p in range(max_p + 1):
            for d in range(max_d + 1):
                for q in range(max_q + 1):
                    if p == 0 and q == 0:
                        continue
                    try:
                        modelo = ARIMA(serie, order=(p, d, q))
                        resultado = modelo.fit()
                        if resultado.aic < melhor_aic:
                            melhor_aic = resultado.aic
                            melhor_ordem = (p, d, q)
                    except Exception:
                        continue
        
        logger.info(f"Melhor ARIMA: {melhor_ordem} (AIC={melhor_aic:.2f})")
        return self.ajustar_arima(serie, melhor_ordem)

    def prever(self, modelo_nome="sarima", passos=15):
        """Gera previsão a partir do modelo ajustado."""
        modelo = self.resultados.get(modelo_nome)
        if modelo is None:
            modelo = self.resultados.get("arima")
        if modelo is None:
            raise ValueError("Nenhum modelo ajustado encontrado")
        
        previsao = modelo.forecast(steps=passos)
        ic = modelo.get_forecast(steps=passos).conf_int()
        
        return {"previsao": previsao, "intervalo_inferior": ic.iloc[:, 0],
                "intervalo_superior": ic.iloc[:, 1]}

    def calcular_acf_pacf(self, serie, nlags=40):
        """Calcula ACF e PACF."""
        from statsmodels.tsa.stattools import acf, pacf
        serie = np.asarray(serie)
        serie = serie[~np.isnan(serie)]
        acf_vals = acf(serie, nlags=min(nlags, len(serie) // 2 - 1))
        pacf_vals = pacf(serie, nlags=min(nlags, len(serie) // 2 - 1))
        return acf_vals, pacf_vals
