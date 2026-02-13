# -*- coding: utf-8 -*-
"""
Módulo 13 - Validador de Dados
Autor: Luiz Tiago Wilcke
Descrição: Validação estatística de dados, detecção de outliers e testes de consistência
"""

import numpy as np
import pandas as pd
from scipy import stats

from logger_sistema import configurar_logger
from excecoes import ErroValidacao

logger = configurar_logger("ValidadorDados")


class ValidadorDados:
    """Valida qualidade e consistência de dados meteorológicos."""

    def __init__(self):
        self.relatorio_validacao = {}

    def validar_completo(self, df, nome="dataset"):
        """Executa validação completa do DataFrame."""
        logger.info(f"Iniciando validação completa: {nome}")
        
        resultados = {
            "nome": nome,
            "n_registros": len(df),
            "n_colunas": len(df.columns),
        }
        
        # 1. Completude
        resultados["completude"] = self._verificar_completude(df)
        
        # 2. Consistência temporal
        if "data_hora" in df.columns or "data" in df.columns:
            resultados["consistencia_temporal"] = self._verificar_consistencia_temporal(df)
        
        # 3. Outliers
        resultados["outliers"] = self._detectar_outliers(df)
        
        # 4. Consistência física
        resultados["consistencia_fisica"] = self._verificar_consistencia_fisica(df)
        
        # 5. Estacionariedade
        resultados["estacionariedade"] = self._testar_estacionariedade(df)
        
        # Score geral
        scores = []
        if "completude" in resultados:
            scores.append(resultados["completude"].get("score", 0))
        resultados["score_geral"] = np.mean(scores) if scores else 0
        
        self.relatorio_validacao[nome] = resultados
        logger.info(f"Validação concluída: score geral = {resultados['score_geral']:.2f}")
        
        return resultados

    def _verificar_completude(self, df):
        """Verifica completude dos dados."""
        resultado = {}
        total_celulas = df.shape[0] * df.shape[1]
        total_faltantes = df.isnull().sum().sum()
        
        resultado["total_celulas"] = total_celulas
        resultado["total_faltantes"] = int(total_faltantes)
        resultado["percentual_completo"] = (1 - total_faltantes / total_celulas) * 100 if total_celulas > 0 else 0
        
        resultado["por_coluna"] = {}
        for col in df.columns:
            pct_faltante = df[col].isnull().mean() * 100
            resultado["por_coluna"][col] = round(pct_faltante, 2)
        
        resultado["score"] = resultado["percentual_completo"] / 100
        return resultado

    def _verificar_consistencia_temporal(self, df):
        """Verifica se não há gaps temporais importantes."""
        col_data = "data_hora" if "data_hora" in df.columns else "data"
        datas = pd.to_datetime(df[col_data]).sort_values()
        
        diferencas = datas.diff().dropna()
        freq_esperada = diferencas.mode().iloc[0] if len(diferencas) > 0 else pd.Timedelta("1D")
        
        gaps = diferencas[diferencas > 2 * freq_esperada]
        
        return {
            "frequencia_detectada": str(freq_esperada),
            "total_gaps": len(gaps),
            "gaps_maiores": [
                {"inicio": str(datas.iloc[i-1]), "duracao": str(g)}
                for i, g in zip(gaps.index[:5], gaps.values[:5])
            ] if len(gaps) > 0 else [],
        }

    def _detectar_outliers(self, df):
        """Detecta outliers usando múltiplos métodos."""
        resultado = {}
        colunas_numericas = df.select_dtypes(include=[np.number]).columns
        
        for col in colunas_numericas:
            valores = df[col].dropna()
            if len(valores) < 10:
                continue
            
            # Método IQR
            q1 = valores.quantile(0.25)
            q3 = valores.quantile(0.75)
            iqr = q3 - q1
            n_outliers_iqr = ((valores < q1 - 1.5 * iqr) | (valores > q3 + 1.5 * iqr)).sum()
            
            # Método Z-score
            z_scores = np.abs(stats.zscore(valores))
            n_outliers_zscore = (z_scores > 3).sum()
            
            if n_outliers_iqr > 0 or n_outliers_zscore > 0:
                resultado[col] = {
                    "outliers_iqr": int(n_outliers_iqr),
                    "outliers_zscore": int(n_outliers_zscore),
                    "percentual": round(n_outliers_iqr / len(valores) * 100, 2),
                }
        
        return resultado

    def _verificar_consistencia_fisica(self, df):
        """Verifica relações físicas entre variáveis."""
        inconsistencias = []
        
        # Temperatura: máxima >= mínima
        if "temperatura_maxima" in df.columns and "temperatura_minima" in df.columns:
            violacoes = (df["temperatura_maxima"] < df["temperatura_minima"]).sum()
            if violacoes > 0:
                inconsistencias.append(f"T_max < T_min em {violacoes} registros")
        
        # Umidade: 0 <= UR <= 100
        if "umidade_relativa" in df.columns:
            violacoes = ((df["umidade_relativa"] < 0) | (df["umidade_relativa"] > 100)).sum()
            if violacoes > 0:
                inconsistencias.append(f"Umidade fora de [0,100] em {violacoes} registros")
        
        # Precipitação: >= 0
        if "precipitacao_mm" in df.columns:
            violacoes = (df["precipitacao_mm"] < 0).sum()
            if violacoes > 0:
                inconsistencias.append(f"Precipitação negativa em {violacoes} registros")
        
        # Ponto de orvalho <= temperatura
        if "ponto_orvalho" in df.columns and "temperatura_celsius" in df.columns:
            violacoes = (df["ponto_orvalho"] > df["temperatura_celsius"] + 0.5).sum()
            if violacoes > 0:
                inconsistencias.append(f"Ponto de orvalho > temperatura em {violacoes} registros")
        
        return {
            "n_inconsistencias": len(inconsistencias),
            "detalhes": inconsistencias,
        }

    def _testar_estacionariedade(self, df):
        """Testa estacionariedade com teste ADF (Augmented Dickey-Fuller)."""
        resultado = {}
        
        variaveis_teste = ["precipitacao_mm", "temperatura_celsius"]
        
        for var in variaveis_teste:
            if var not in df.columns:
                continue
            
            serie = df[var].dropna()
            if len(serie) < 50:
                continue
            
            try:
                from statsmodels.tsa.stattools import adfuller
                adf_resultado = adfuller(serie, autolag="AIC")
                resultado[var] = {
                    "estatistica_adf": round(adf_resultado[0], 4),
                    "p_valor": round(adf_resultado[1], 6),
                    "estacionaria": adf_resultado[1] < 0.05,
                    "valores_criticos": {
                        k: round(v, 4) for k, v in adf_resultado[4].items()
                    },
                }
            except Exception as e:
                resultado[var] = {"erro": str(e)}
        
        return resultado

    def gerar_relatorio_texto(self, nome=None):
        """Gera relatório de validação em formato texto."""
        if nome and nome in self.relatorio_validacao:
            relatorios = {nome: self.relatorio_validacao[nome]}
        else:
            relatorios = self.relatorio_validacao
        
        linhas = ["=" * 60, "RELATÓRIO DE VALIDAÇÃO DE DADOS", "=" * 60]
        
        for nome_ds, resultado in relatorios.items():
            linhas.append(f"\nDataset: {nome_ds}")
            linhas.append(f"Registros: {resultado['n_registros']}")
            linhas.append(f"Score Geral: {resultado.get('score_geral', 0):.2%}")
            
            if "completude" in resultado:
                comp = resultado["completude"]
                linhas.append(f"Completude: {comp['percentual_completo']:.1f}%")
            
            if "outliers" in resultado:
                n_vars_outlier = len(resultado["outliers"])
                linhas.append(f"Variáveis com outliers: {n_vars_outlier}")
            
            if "consistencia_fisica" in resultado:
                n_inc = resultado["consistencia_fisica"]["n_inconsistencias"]
                linhas.append(f"Inconsistências físicas: {n_inc}")
        
        return "\n".join(linhas)
