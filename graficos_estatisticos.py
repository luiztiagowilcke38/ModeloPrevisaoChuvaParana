# -*- coding: utf-8 -*-
"""
Módulo 40 - Gráficos Estatísticos
Autor: Luiz Tiago Wilcke
Descrição: Gráficos de análise estatística
           Gráficos 11-15 (de 20)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from gerador_graficos_base import GeradorGraficosBase
from logger_sistema import configurar_logger

logger = configurar_logger("GraficosEstatisticos")


class GraficosEstatisticos(GeradorGraficosBase):
    """Gráficos de análise estatística."""

    def grafico_11_distribuicao_precipitacao(self, dados, nome_distribuicao="Gamma", params=None):
        """Gráfico 11: Histograma + distribuição ajustada."""
        fig, ax = self.criar_figura(figsize=(12, 7))
        
        dados_pos = np.asarray(dados)
        dados_pos = dados_pos[dados_pos > 0]
        
        ax.hist(dados_pos, bins=50, density=True, color="#1E88E5", alpha=0.6,
               edgecolor="white", label="Dados Observados")
        
        # Ajustar distribuição
        if params is None:
            params = stats.gamma.fit(dados_pos, floc=0)
        
        x = np.linspace(dados_pos.min(), dados_pos.max(), 200)
        pdf = stats.gamma.pdf(x, *params)
        ax.plot(x, pdf, "r-", linewidth=2, label=f"{nome_distribuicao} ajustada")
        
        ax.set_xlabel("Precipitação (mm)", fontsize=12)
        ax.set_ylabel("Densidade", fontsize=12)
        ax.set_title("Distribuição de Precipitação Diária", fontsize=14, fontweight="bold")
        self.adicionar_legenda(ax)
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "11_distribuicao_precipitacao", "estatisticos")

    def grafico_12_qqplot(self, dados, distribuicao="norm"):
        """Gráfico 12: Q-Q Plot."""
        fig, ax = self.criar_figura(figsize=(10, 10))
        
        dados_limpos = np.asarray(dados)
        dados_limpos = dados_limpos[~np.isnan(dados_limpos)]
        
        stats.probplot(dados_limpos, dist=distribuicao, plot=ax)
        
        ax.set_title("Q-Q Plot da Precipitação", fontsize=14, fontweight="bold")
        ax.get_lines()[0].set_markerfacecolor("#1E88E5")
        ax.get_lines()[0].set_markersize(4)
        ax.get_lines()[1].set_color("#E53935")
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "12_qqplot", "estatisticos")

    def grafico_13_valores_extremos(self, maximos_anuais, niveis_retorno, periodos):
        """Gráfico 13: Análise de valores extremos com períodos de retorno."""
        fig, (ax1, ax2) = self.criar_figura(nrows=1, ncols=2, figsize=(16, 7))
        
        # Gráfico de Gumbel
        n = len(maximos_anuais)
        maximos_ord = np.sort(maximos_anuais)
        T_empirico = (n + 1) / (n + 1 - np.arange(n))
        
        ax1.scatter(np.log(T_empirico), maximos_ord, color="#1E88E5", s=40, zorder=5)
        ax1.set_xlabel("ln(Período de Retorno)")
        ax1.set_ylabel("Precipitação Máxima (mm)")
        ax1.set_title("Gráfico de Gumbel", fontsize=13, fontweight="bold")
        
        # Níveis de retorno
        periodos_arr = np.array(periodos)
        niveis = np.array([niveis_retorno.get(f"{T}_anos", 0) for T in periodos])
        
        ax2.bar(range(len(periodos)), niveis, color=plt.cm.RdYlBu_r(np.linspace(0.2, 0.9, len(periodos))),
               edgecolor="gray")
        ax2.set_xticks(range(len(periodos)))
        ax2.set_xticklabels([f"{T} anos" for T in periodos])
        ax2.set_ylabel("Precipitação (mm)")
        ax2.set_title("Níveis de Retorno", fontsize=13, fontweight="bold")
        
        for i, v in enumerate(niveis):
            ax2.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=9)
        
        fig.suptitle("Análise de Valores Extremos de Precipitação", fontsize=14, fontweight="bold")
        fig.tight_layout()
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "13_valores_extremos", "estatisticos")

    def grafico_14_posterior_bayesiano(self, amostras, nomes_parametros):
        """Gráfico 14: Distribuições posteriori dos parâmetros bayesianos."""
        n_params = amostras.shape[1]
        fig, axes = self.criar_figura(nrows=n_params, ncols=2, figsize=(14, 4*n_params))
        
        if n_params == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(n_params):
            # Histograma da posteriori
            axes[i, 0].hist(amostras[:, i], bins=50, density=True,
                           color="#1E88E5", alpha=0.7, edgecolor="white")
            axes[i, 0].axvline(amostras[:, i].mean(), color="#E53935", linewidth=2,
                              linestyle="--", label=f"Média={amostras[:, i].mean():.3f}")
            axes[i, 0].set_xlabel(nomes_parametros[i])
            axes[i, 0].set_ylabel("Densidade")
            axes[i, 0].set_title(f"Posteriori: {nomes_parametros[i]}", fontweight="bold")
            axes[i, 0].legend()
            
            # Trace plot
            axes[i, 1].plot(amostras[:, i], color="#1E88E5", alpha=0.5, linewidth=0.5)
            axes[i, 1].set_xlabel("Iteração MCMC")
            axes[i, 1].set_ylabel(nomes_parametros[i])
            axes[i, 1].set_title(f"Trace: {nomes_parametros[i]}", fontweight="bold")
        
        fig.suptitle("Inferência Bayesiana - Distribuições Posteriori", fontsize=14, fontweight="bold")
        fig.tight_layout()
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "14_posterior_bayesiano", "estatisticos")

    def grafico_15_wavelet(self, potencia_2d, frequencias, titulo="Espectro Wavelet"):
        """Gráfico 15: Escalograma wavelet."""
        fig, ax = self.criar_figura(figsize=(14, 8))
        
        im = ax.imshow(np.abs(potencia_2d), aspect="auto", cmap="jet",
                      extent=[0, potencia_2d.shape[1], frequencias[-1], frequencias[0]])
        
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("Potência", fontsize=12)
        
        ax.set_xlabel("Tempo", fontsize=12)
        ax.set_ylabel("Frequência", fontsize=12)
        ax.set_title(titulo, fontsize=14, fontweight="bold")
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "15_wavelet", "estatisticos")
