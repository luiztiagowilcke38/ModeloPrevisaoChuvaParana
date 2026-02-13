# -*- coding: utf-8 -*-
"""
Módulo 12 - Gerador de Features
Autor: Luiz Tiago Wilcke
Descrição: Engenharia de features para modelos de previsão de chuva
"""

import numpy as np
import pandas as pd
from scipy.signal import detrend

from logger_sistema import configurar_logger

logger = configurar_logger("GeradorFeatures")


class GeradorFeatures:
    """Gera features avançadas para modelos de previsão."""

    def __init__(self):
        self.features_geradas = []

    def gerar_todas_features(self, df):
        """Gera todas as features disponíveis."""
        logger.info("Gerando features avançadas...")
        df = df.copy()
        df = self._features_temporais(df)
        df = self._features_lags(df)
        df = self._features_estatisticas_moveis(df)
        df = self._features_ciclicas(df)
        df = self._features_interacoes(df)
        df = self._features_tendencia(df)
        logger.info(f"Total de features: {len(df.columns)} colunas")
        return df

    def _features_temporais(self, df):
        """Features baseadas na data/hora."""
        col_data = "data_hora" if "data_hora" in df.columns else "data"
        if col_data not in df.columns:
            return df
        
        datas = pd.to_datetime(df[col_data])
        df["dia_ano"] = datas.dt.dayofyear
        df["mes"] = datas.dt.month
        df["dia_semana"] = datas.dt.dayofweek
        df["semana_ano"] = datas.dt.isocalendar().week.astype(int)
        df["trimestre"] = datas.dt.quarter
        
        # Estação do ano (hemisfério sul)
        df["estacao"] = df["mes"].map(lambda m: 0 if m in [12,1,2] else (1 if m in [3,4,5] else (2 if m in [6,7,8] else 3)))
        
        return df

    def _features_lags(self, df, max_lag=7):
        """Features de lag temporal para precipitação e temperatura."""
        variaveis_lag = ["precipitacao_mm", "temperatura_celsius", "umidade_relativa", "pressao_hpa"]
        
        for var in variaveis_lag:
            if var not in df.columns:
                continue
            for lag in [1, 2, 3, 5, 7]:
                if lag <= max_lag:
                    df[f"{var}_lag{lag}"] = df[var].shift(lag)
            
            # Diferenças
            df[f"{var}_diff1"] = df[var].diff(1)
            df[f"{var}_diff7"] = df[var].diff(7)
        
        return df

    def _features_estatisticas_moveis(self, df):
        """Estatísticas de janela móvel."""
        variaveis = ["precipitacao_mm", "temperatura_celsius", "umidade_relativa"]
        janelas = [3, 7, 14, 30]
        
        for var in variaveis:
            if var not in df.columns:
                continue
            for janela in janelas:
                df[f"{var}_media_{janela}d"] = df[var].rolling(window=janela, min_periods=1).mean()
                df[f"{var}_std_{janela}d"] = df[var].rolling(window=janela, min_periods=1).std()
                df[f"{var}_max_{janela}d"] = df[var].rolling(window=janela, min_periods=1).max()
                df[f"{var}_min_{janela}d"] = df[var].rolling(window=janela, min_periods=1).min()
        
        # Dias consecutivos de chuva
        if "precipitacao_mm" in df.columns:
            chuva = (df["precipitacao_mm"] > 0.1).astype(int)
            grupos = chuva.ne(chuva.shift()).cumsum()
            df["dias_consecutivos_chuva"] = chuva.groupby(grupos).cumsum()
            df["dias_consecutivos_seco"] = (1 - chuva).groupby(grupos).cumsum()
        
        return df

    def _features_ciclicas(self, df):
        """Codificação cíclica de variáveis temporais."""
        if "dia_ano" in df.columns:
            df["dia_ano_sin"] = np.sin(2 * np.pi * df["dia_ano"] / 365)
            df["dia_ano_cos"] = np.cos(2 * np.pi * df["dia_ano"] / 365)
        
        if "mes" in df.columns:
            df["mes_sin"] = np.sin(2 * np.pi * df["mes"] / 12)
            df["mes_cos"] = np.cos(2 * np.pi * df["mes"] / 12)
        
        if "direcao_vento" in df.columns:
            df["vento_u"] = -df.get("velocidade_vento", 1) * np.sin(np.radians(df["direcao_vento"]))
            df["vento_v"] = -df.get("velocidade_vento", 1) * np.cos(np.radians(df["direcao_vento"]))
        
        return df

    def _features_interacoes(self, df):
        """Features de interação entre variáveis."""
        if "temperatura_celsius" in df.columns and "umidade_relativa" in df.columns:
            df["temp_x_umidade"] = df["temperatura_celsius"] * df["umidade_relativa"]
            
            # Índice de desconforto térmico
            T = df["temperatura_celsius"]
            RH = df["umidade_relativa"]
            df["indice_desconforto"] = T - 0.55 * (1 - 0.01 * RH) * (T - 14.5)
        
        if "velocidade_vento" in df.columns and "umidade_relativa" in df.columns:
            df["vento_x_umidade"] = df["velocidade_vento"] * df["umidade_relativa"]
        
        if "pressao_hpa" in df.columns:
            df["tendencia_pressao"] = df["pressao_hpa"].diff(1)
            df["tendencia_pressao_24h"] = df["pressao_hpa"].diff(1)  # para dados diários
        
        return df

    def _features_tendencia(self, df):
        """Features de tendência e sazonalidade."""
        if "precipitacao_mm" in df.columns:
            n = len(df)
            if n > 30:
                # Tendência linear
                x = np.arange(n)
                try:
                    serie_limpa = df["precipitacao_mm"].fillna(0).values
                    coefs = np.polyfit(x, serie_limpa, 1)
                    df["tendencia_linear_precip"] = coefs[0] * x + coefs[1]
                    df["residuo_tendencia_precip"] = serie_limpa - df["tendencia_linear_precip"]
                except Exception:
                    pass
        
        return df

    def selecionar_features_previsao(self, df):
        """Seleciona features relevantes para previsão, removendo alvo e datas."""
        colunas_excluir = ["data_hora", "data", "fonte", "precipitacao_mm"]
        features = [c for c in df.columns if c not in colunas_excluir and df[c].dtype in [np.float64, np.int64, np.float32, np.int32]]
        return features
