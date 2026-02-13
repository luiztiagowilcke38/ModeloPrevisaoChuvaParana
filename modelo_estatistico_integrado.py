# -*- coding: utf-8 -*-
"""
Módulo 45 - Modelo Estatístico Integrado
Autor: Luiz Tiago Wilcke
Descrição: Integra todos os modelos estatísticos em uma análise coerente
"""

import numpy as np
import pandas as pd
from analise_series_temporais import AnaliseSeriesTemporais
from estatistica_bayesiana import EstatisticaBayesiana
from distribuicoes_extremos import DistribuicoesExtremos
from analise_wavelets import AnaliseWavelets
from processos_estocasticos import ProcessosEstocasticos
from teste_hipoteses import TesteHipoteses
from logger_sistema import configurar_logger

logger = configurar_logger("ModeloEstatisticoIntegrado")


class ModeloEstatisticoIntegrado:
    """Integra todas as análises estatísticas."""

    def __init__(self):
        self.series_temporais = AnaliseSeriesTemporais()
        self.bayesiano = EstatisticaBayesiana()
        self.extremos = DistribuicoesExtremos()
        self.wavelets = AnaliseWavelets()
        self.estocastico = ProcessosEstocasticos()
        self.hipoteses = TesteHipoteses()

    def analise_completa(self, serie_precipitacao):
        """Executa análise estatística completa."""
        serie = np.asarray(serie_precipitacao, dtype=float)
        serie_limpa = serie[~np.isnan(serie)]
        
        resultados = {}
        
        # 1. Resumo estatístico
        logger.info("Calculando resumo estatístico...")
        resultados["resumo"] = self.hipoteses.resumo_estatistico(serie_limpa, "precipitação")
        
        # 2. Teste de estacionariedade
        logger.info("Testando estacionariedade...")
        resultados["adf"] = self.series_temporais.teste_adf(serie_limpa)
        
        # 3. Teste de tendência
        logger.info("Testando tendência (Mann-Kendall)...")
        resultados["tendencia"] = self.hipoteses.teste_mann_kendall(serie_limpa)
        
        # 4. Decomposição
        logger.info("Decompondo série temporal...")
        try:
            resultados["decomposicao"] = self.series_temporais.decompor_serie(serie_limpa)
        except Exception as e:
            logger.warning(f"Erro na decomposição: {e}")
            resultados["decomposicao"] = None
        
        # 5. ACF/PACF
        logger.info("Calculando ACF/PACF...")
        acf_v, pacf_v = self.series_temporais.calcular_acf_pacf(serie_limpa)
        resultados["acf"] = acf_v
        resultados["pacf"] = pacf_v
        
        # 6. SARIMA
        logger.info("Ajustando SARIMA...")
        try:
            resultados["sarima"] = self.series_temporais.ajustar_sarima(serie_limpa)
        except Exception as e:
            logger.warning(f"SARIMA falhou, tentando ARIMA: {e}")
            try:
                resultados["arima"] = self.series_temporais.ajustar_arima(serie_limpa)
            except Exception:
                logger.warning("ARIMA também falhou")
        
        # 7. Análise Bayesiana
        logger.info("Inferência bayesiana...")
        try:
            resultados["bayesiano"] = self.bayesiano.modelo_precipitacao_gamma(serie_limpa)
        except Exception as e:
            logger.warning(f"Análise bayesiana falhou: {e}")
        
        # 8. Valores extremos
        logger.info("Análise de valores extremos...")
        if len(serie_limpa) > 365:
            n_anos = len(serie_limpa) // 365
            maximos_anuais = [serie_limpa[i*365:(i+1)*365].max() for i in range(n_anos)]
            try:
                resultados["gev"] = self.extremos.ajustar_gev(maximos_anuais)
                resultados["niveis_retorno"] = self.extremos.calcular_periodos_retorno(resultados["gev"])
            except Exception as e:
                logger.warning(f"GEV falhou: {e}")
        
        # 9. Wavelets
        logger.info("Análise wavelet...")
        try:
            resultados["wavelet"] = self.wavelets.espectro_potencia_wavelet(serie_limpa)
            resultados["periodos_dominantes"] = self.wavelets.detectar_periodos_dominantes(serie_limpa)
        except Exception as e:
            logger.warning(f"Wavelets falhou: {e}")
        
        # 10. Modelo Markov-Gamma
        logger.info("Modelo estocástico (Markov-Gamma)...")
        try:
            resultados["markov_gamma"] = self.estocastico.modelo_chuva_markov_gamma(serie_limpa)
        except Exception as e:
            logger.warning(f"Markov-Gamma falhou: {e}")
        
        logger.info("Análise estatística completa concluída")
        return resultados

    def gerar_previsao_estatistica(self, resultados, n_dias=15):
        """Gera previsão combinando múltiplos modelos estatísticos."""
        previsoes = {}
        
        # SARIMA/ARIMA
        try:
            prev_ts = self.series_temporais.prever(passos=n_dias)
            previsoes["sarima"] = prev_ts["previsao"].values
        except Exception:
            pass
        
        # Markov-Gamma
        if "markov_gamma" in resultados:
            try:
                previsoes["markov_gamma"] = self.estocastico.simular_chuva_markov_gamma(
                    resultados["markov_gamma"], n_dias
                )[:n_dias]
            except Exception:
                pass
        
        # Média das previsões
        if previsoes:
            todas = np.array(list(previsoes.values()))
            previsoes["ensemble_estatistico"] = np.mean(todas, axis=0)
        
        return previsoes
