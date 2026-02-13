# -*- coding: utf-8 -*-
"""
Módulo 39 - Gráficos Temporais
Autor: Luiz Tiago Wilcke
Descrição: Séries temporais e análises sazonais
           Gráficos 6-10 (de 20)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gerador_graficos_base import GeradorGraficosBase
from logger_sistema import configurar_logger

logger = configurar_logger("GraficosTemporais")


class GraficosTemporais(GeradorGraficosBase):
    """Gráficos de séries temporais."""

    def grafico_06_serie_precipitacao(self, datas, precipitacao, media_movel=None):
        """Gráfico 6: Série temporal de precipitação com média móvel."""
        fig, ax = self.criar_figura(figsize=(14, 6))
        
        ax.bar(range(len(precipitacao)), precipitacao, color="#1E88E5", alpha=0.6,
               label="Precipitação Diária", width=1.0)
        
        if media_movel is not None:
            ax.plot(media_movel, color="#E53935", linewidth=2, label="Média Móvel (30 dias)")
        
        ax.set_xlabel("Dia")
        ax.set_ylabel("Precipitação (mm)")
        ax.set_title("Série Temporal de Precipitação - Paraná", fontsize=14, fontweight="bold")
        self.adicionar_legenda(ax)
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "06_serie_precipitacao", "temporais")

    def grafico_07_decomposicao_sazonal(self, decomposicao):
        """Gráfico 7: Decomposição sazonal (tendência + sazonalidade + resíduo)."""
        fig, axes = self.criar_figura(nrows=4, ncols=1, figsize=(14, 12))
        
        componentes = [
            ("Observado", decomposicao["observado"], "#1E88E5"),
            ("Tendência", decomposicao["tendencia"], "#43A047"),
            ("Sazonalidade", decomposicao["sazonal"], "#FB8C00"),
            ("Resíduo", decomposicao["residuo"], "#E53935"),
        ]
        
        for ax, (nome, dados, cor) in zip(axes, componentes):
            dados_s = pd.Series(dados).dropna()
            ax.plot(dados_s.values, color=cor, linewidth=1)
            ax.set_ylabel(nome, fontsize=11)
            ax.grid(alpha=0.3)
        
        axes[0].set_title("Decomposição STL da Precipitação", fontsize=14, fontweight="bold")
        axes[-1].set_xlabel("Tempo")
        fig.tight_layout()
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "07_decomposicao_sazonal", "temporais")

    def grafico_08_ciclo_anual(self, precipitacao_mensal):
        """Gráfico 8: Ciclo anual de precipitação (boxplot mensal)."""
        fig, ax = self.criar_figura(figsize=(12, 7))
        
        meses = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun",
                 "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
        
        bp = ax.boxplot([precipitacao_mensal.get(m, [0]) for m in range(1, 13)],
                       labels=meses, patch_artist=True)
        
        cores = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, 12))
        for patch, cor in zip(bp["boxes"], cores):
            patch.set_facecolor(cor)
            patch.set_alpha(0.7)
        
        ax.set_xlabel("Mês", fontsize=12)
        ax.set_ylabel("Precipitação (mm)", fontsize=12)
        ax.set_title("Ciclo Anual de Precipitação - Paraná", fontsize=14, fontweight="bold")
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "08_ciclo_anual", "temporais")

    def grafico_09_climatologia(self, meses, medias, desvios):
        """Gráfico 9: Climatologia com intervalos de confiança."""
        fig, ax = self.criar_figura(figsize=(12, 7))
        
        ax.plot(meses, medias, "o-", color="#1E88E5", linewidth=2,
               markersize=8, label="Média")
        ax.fill_between(meses, np.array(medias) - np.array(desvios),
                        np.array(medias) + np.array(desvios),
                        alpha=0.2, color="#1E88E5", label="±1σ")
        ax.fill_between(meses, np.array(medias) - 2*np.array(desvios),
                        np.array(medias) + 2*np.array(desvios),
                        alpha=0.1, color="#1E88E5", label="±2σ")
        
        ax.set_xlabel("Mês")
        ax.set_ylabel("Precipitação (mm)")
        ax.set_title("Climatologia da Precipitação - Paraná", fontsize=14, fontweight="bold")
        self.adicionar_legenda(ax)
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "09_climatologia", "temporais")

    def grafico_10_acf_pacf(self, acf_valores, pacf_valores, nlags=40):
        """Gráfico 10: ACF e PACF."""
        fig, (ax1, ax2) = self.criar_figura(nrows=2, ncols=1, figsize=(12, 8))
        
        nlags = min(nlags, len(acf_valores) - 1)
        lags = np.arange(nlags + 1)
        
        ax1.bar(lags, acf_valores[:nlags+1], color="#1E88E5", alpha=0.7)
        ic = 1.96 / np.sqrt(len(acf_valores) * 10)
        ax1.axhline(y=ic, linestyle="--", color="red", alpha=0.5)
        ax1.axhline(y=-ic, linestyle="--", color="red", alpha=0.5)
        ax1.set_title("Função de Autocorrelação (ACF)", fontsize=13, fontweight="bold")
        ax1.set_ylabel("ACF")
        
        ax2.bar(lags, pacf_valores[:nlags+1], color="#43A047", alpha=0.7)
        ax2.axhline(y=ic, linestyle="--", color="red", alpha=0.5)
        ax2.axhline(y=-ic, linestyle="--", color="red", alpha=0.5)
        ax2.set_title("Função de Autocorrelação Parcial (PACF)", fontsize=13, fontweight="bold")
        ax2.set_xlabel("Lag")
        ax2.set_ylabel("PACF")
        
        fig.tight_layout()
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "10_acf_pacf", "temporais")
