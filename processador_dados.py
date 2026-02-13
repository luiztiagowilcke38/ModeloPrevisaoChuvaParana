# -*- coding: utf-8 -*-
"""
Módulo 10 - Processador de Dados Meteorológicos
Autor: Luiz Tiago Wilcke
Descrição: Limpeza, normalização e preparação de dados brutos
"""

import pandas as pd
import numpy as np
from scipy import stats

from logger_sistema import configurar_logger
from excecoes import ErroProcessamentoDados

logger = configurar_logger("ProcessadorDados")


class ProcessadorDados:
    """Processa e limpa dados meteorológicos brutos."""

    def __init__(self):
        self.estatisticas_processamento = {}

    def processar_dados_completos(self, dados_brutos):
        """Pipeline completo de processamento de dados."""
        logger.info("Iniciando processamento completo de dados")
        
        if isinstance(dados_brutos, dict):
            dados_processados = {}
            for chave, valor in dados_brutos.items():
                df = valor["dados"] if isinstance(valor, dict) and "dados" in valor else valor
                df_proc = self._processar_dataframe(df, chave)
                if isinstance(valor, dict):
                    dados_processados[chave] = {"dados": df_proc, "estacao": valor.get("estacao", {})}
                else:
                    dados_processados[chave] = df_proc
            return dados_processados
        else:
            return self._processar_dataframe(dados_brutos, "unico")

    def _processar_dataframe(self, df, identificador):
        """Processa um DataFrame individual."""
        if df is None or len(df) == 0:
            return df
        
        df = df.copy()
        n_original = len(df)
        
        # 1. Converter tipos
        df = self._converter_tipos(df)
        
        # 2. Remover duplicatas
        if "data_hora" in df.columns:
            df = df.drop_duplicates(subset=["data_hora"], keep="first")
        
        # 3. Tratar valores fora de faixa
        df = self._tratar_faixas_validas(df)
        
        # 4. Preencher dados faltantes
        df = self._preencher_faltantes(df)
        
        # 5. Calcular variáveis derivadas
        df = self._calcular_derivadas(df)
        
        n_final = len(df)
        logger.info(f"[{identificador}] Processamento: {n_original} → {n_final} registros")
        
        self.estatisticas_processamento[identificador] = {
            "registros_originais": n_original,
            "registros_finais": n_final,
            "percentual_faltantes": df.isnull().mean().mean() * 100,
        }
        
        return df

    def _converter_tipos(self, df):
        """Converte colunas para tipos apropriados."""
        if "data_hora" in df.columns:
            df["data_hora"] = pd.to_datetime(df["data_hora"], errors="coerce")
        if "data" in df.columns:
            df["data"] = pd.to_datetime(df["data"], errors="coerce")
        
        colunas_numericas = df.select_dtypes(include=["object"]).columns
        for col in colunas_numericas:
            if col not in ["data_hora", "data", "fonte"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        
        return df

    def _tratar_faixas_validas(self, df):
        """Remove valores fora das faixas físicas válidas."""
        faixas = {
            "temperatura_celsius": (-15, 50),
            "temperatura_maxima": (-10, 55),
            "temperatura_minima": (-20, 45),
            "umidade_relativa": (0, 100),
            "umidade_maxima": (0, 100),
            "umidade_minima": (0, 100),
            "pressao_hpa": (850, 1100),
            "velocidade_vento": (0, 60),
            "rajada_vento": (0, 100),
            "precipitacao_mm": (0, 300),
            "radiacao_solar": (0, 600),
            "ponto_orvalho": (-30, 40),
        }
        
        for coluna, (vmin, vmax) in faixas.items():
            if coluna in df.columns:
                mascara_invalida = (df[coluna] < vmin) | (df[coluna] > vmax)
                n_invalidos = mascara_invalida.sum()
                if n_invalidos > 0:
                    df.loc[mascara_invalida, coluna] = np.nan
                    logger.debug(f"  {coluna}: {n_invalidos} valores fora de faixa removidos")
        
        return df

    def _preencher_faltantes(self, df):
        """Preenche dados faltantes usando interpolação."""
        colunas_numericas = df.select_dtypes(include=[np.number]).columns
        
        for col in colunas_numericas:
            pct_faltante = df[col].isnull().mean() * 100
            
            if pct_faltante > 0 and pct_faltante < 50:
                # Interpolação linear para gaps pequenos
                df[col] = df[col].interpolate(method="linear", limit=5)
                # Média móvel para gaps maiores 
                media_movel = df[col].rolling(window=7, min_periods=1, center=True).mean()
                df[col] = df[col].fillna(media_movel)
            elif pct_faltante >= 50:
                # Preencher com mediana sazonal se mais de metade faltando
                if "data_hora" in df.columns or "data" in df.columns:
                    col_data = "data_hora" if "data_hora" in df.columns else "data"
                    df["_mes"] = pd.to_datetime(df[col_data]).dt.month
                    mediana_mensal = df.groupby("_mes")[col].transform("median")
                    df[col] = df[col].fillna(mediana_mensal)
                    df = df.drop(columns=["_mes"], errors="ignore")
                
                # Preencher restantes com mediana global
                df[col] = df[col].fillna(df[col].median())
        
        return df

    def _calcular_derivadas(self, df):
        """Calcula variáveis meteorológicas derivadas."""
        # Amplitude térmica
        if "temperatura_maxima" in df.columns and "temperatura_minima" in df.columns:
            df["amplitude_termica"] = df["temperatura_maxima"] - df["temperatura_minima"]
        
        # Déficit de pressão de vapor (VPD)
        if "temperatura_celsius" in df.columns and "umidade_relativa" in df.columns:
            es = 6.1078 * np.exp(
                (17.27 * df["temperatura_celsius"]) / (df["temperatura_celsius"] + 237.3)
            )
            ea = es * df["umidade_relativa"] / 100.0
            df["deficit_pressao_vapor"] = es - ea
        
        # Índice de calor
        if "temperatura_celsius" in df.columns and "umidade_relativa" in df.columns:
            T = df["temperatura_celsius"]
            RH = df["umidade_relativa"]
            df["indice_calor"] = (
                -8.784 + 1.611 * T + 2.338 * RH
                - 0.1461 * T * RH - 0.01230 * T**2
                - 0.01642 * RH**2 + 0.002211 * T**2 * RH
                + 0.000725 * T * RH**2 - 0.000003582 * T**2 * RH**2
            )
        
        # Precipitação acumulada (7 dias)
        if "precipitacao_mm" in df.columns:
            df["precipitacao_acum_7d"] = df["precipitacao_mm"].rolling(
                window=7, min_periods=1
            ).sum()
            df["precipitacao_acum_30d"] = df["precipitacao_mm"].rolling(
                window=30, min_periods=1
            ).sum()
            df["dia_chuvoso"] = (df["precipitacao_mm"] > 0.1).astype(int)
        
        return df

    def obter_estatisticas(self):
        """Retorna estatísticas do processamento."""
        return self.estatisticas_processamento
