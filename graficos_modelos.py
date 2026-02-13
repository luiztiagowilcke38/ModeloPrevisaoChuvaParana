# -*- coding: utf-8 -*-
"""
Módulo 41 - Gráficos de Modelos e Previsão
Autor: Luiz Tiago Wilcke
Descrição: Gráficos de resultados de modelos e previsões
           Gráficos 16-20 (de 20)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gerador_graficos_base import GeradorGraficosBase
from logger_sistema import configurar_logger

logger = configurar_logger("GraficosModelos")


class GraficosModelos(GeradorGraficosBase):
    """Gráficos de resultados de modelos e previsão."""

    def grafico_16_comparacao_modelos(self, metricas_modelos):
        """Gráfico 16: Comparação de performance de modelos (radar chart)."""
        fig, ax = self.criar_figura(figsize=(10, 10))
        
        modelos = list(metricas_modelos.keys())[:8]
        metricas_nomes = ["R²", "NSE", "Correlação", "Willmott_d"]
        
        n_metricas = len(metricas_nomes)
        angulos = np.linspace(0, 2 * np.pi, n_metricas, endpoint=False).tolist()
        angulos.append(angulos[0])
        
        ax = fig.add_subplot(111, polar=True)
        
        cores = plt.cm.Set2(np.linspace(0, 1, len(modelos)))
        
        for i, modelo in enumerate(modelos):
            valores = [max(metricas_modelos[modelo].get(m, 0), 0) for m in metricas_nomes]
            valores.append(valores[0])
            ax.plot(angulos, valores, "o-", linewidth=2, color=cores[i], label=modelo)
            ax.fill(angulos, valores, alpha=0.1, color=cores[i])
        
        ax.set_xticks(angulos[:-1])
        ax.set_xticklabels(metricas_nomes, fontsize=10)
        ax.set_title("Comparação de Modelos", fontsize=14, fontweight="bold", pad=20)
        ax.legend(loc="lower right", bbox_to_anchor=(1.3, 0))
        
        return self.salvar_grafico(fig, "16_comparacao_modelos", "modelos")

    def grafico_17_previsao_serie(self, y_real, y_previsto, ic_inferior=None, ic_superior=None):
        """Gráfico 17: Séries de previsão vs observação."""
        fig, ax = self.criar_figura(figsize=(14, 7))
        
        ax.plot(y_real, color="#1E88E5", linewidth=1.5, label="Observado", alpha=0.8)
        ax.plot(y_previsto, color="#E53935", linewidth=1.5, label="Previsto", alpha=0.8)
        
        if ic_inferior is not None and ic_superior is not None:
            x = range(len(ic_inferior))
            ax.fill_between(x, ic_inferior, ic_superior, alpha=0.15, color="#E53935",
                          label="IC 95%")
        
        ax.set_xlabel("Tempo")
        ax.set_ylabel("Precipitação (mm)")
        ax.set_title("Previsão de Precipitação - Observado vs Previsto", fontsize=14, fontweight="bold")
        self.adicionar_legenda(ax)
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "17_previsao_serie", "modelos")

    def grafico_18_scatter_observado_previsto(self, y_real, y_previsto, metricas=None):
        """Gráfico 18: Scatter plot observado vs previsto."""
        fig, ax = self.criar_figura(figsize=(10, 10))
        
        ax.scatter(y_real, y_previsto, color="#1E88E5", alpha=0.4, s=15, edgecolor="none")
        
        # Linha 1:1
        lim_max = max(np.max(y_real), np.max(y_previsto))
        ax.plot([0, lim_max], [0, lim_max], "k--", linewidth=1.5, label="Linha 1:1")
        
        # Regressão linear
        z = np.polyfit(y_real, y_previsto, 1)
        p = np.poly1d(z)
        x_reg = np.linspace(0, lim_max, 100)
        ax.plot(x_reg, p(x_reg), "r-", linewidth=1.5, label=f"Regressão: y={z[0]:.2f}x+{z[1]:.2f}")
        
        if metricas:
            texto = f"R² = {metricas.get('R²', 0):.3f}\nRMSE = {metricas.get('RMSE', 0):.2f}\nNSE = {metricas.get('NSE', 0):.3f}"
            ax.text(0.05, 0.95, texto, transform=ax.transAxes, fontsize=11,
                   verticalalignment="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))
        
        ax.set_xlabel("Observado (mm)", fontsize=12)
        ax.set_ylabel("Previsto (mm)", fontsize=12)
        ax.set_title("Dispersão: Observado vs Previsto", fontsize=14, fontweight="bold")
        self.adicionar_legenda(ax)
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "18_scatter_obs_prev", "modelos")

    def grafico_19_importancia_features(self, nomes, importancias, top_n=20):
        """Gráfico 19: Importância das features (Random Forest)."""
        fig, ax = self.criar_figura(figsize=(12, 8))
        
        idx = np.argsort(importancias)[-top_n:]
        
        cores = plt.cm.RdYlBu_r(np.linspace(0.2, 0.9, len(idx)))
        
        ax.barh(range(len(idx)), importancias[idx], color=cores, edgecolor="gray")
        ax.set_yticks(range(len(idx)))
        ax.set_yticklabels([nomes[i] for i in idx], fontsize=9)
        ax.set_xlabel("Importância", fontsize=12)
        ax.set_title(f"Top {top_n} Features Mais Importantes", fontsize=14, fontweight="bold")
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "19_importancia_features", "modelos")

    def grafico_20_previsao_municipios(self, municipios, previsoes, observados=None):
        """Gráfico 20: Previsão para principais municípios."""
        fig, axes = self.criar_figura(nrows=3, ncols=3, figsize=(18, 14))
        axes = axes.flatten()
        
        n_municipios = min(len(municipios), 9)
        
        for i in range(n_municipios):
            ax = axes[i]
            ax.plot(previsoes[i], color="#E53935", linewidth=2, label="Previsto")
            if observados is not None and i < len(observados):
                ax.plot(observados[i], color="#1E88E5", linewidth=1, alpha=0.7, label="Observado")
            ax.set_title(municipios[i], fontsize=11, fontweight="bold")
            ax.set_ylabel("mm")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
        
        for i in range(n_municipios, len(axes)):
            axes[i].set_visible(False)
        
        fig.suptitle("Previsão de Precipitação por Município", fontsize=16, fontweight="bold")
        fig.tight_layout()
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "20_previsao_municipios", "modelos")
