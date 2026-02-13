# -*- coding: utf-8 -*-
"""
Módulo 38 - Gráficos Espaciais (Mapas)
Autor: Luiz Tiago Wilcke
Descrição: Mapas de precipitação e campos meteorológicos do Paraná
           Gráficos 1-5 (de 20)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import matplotlib.patches as mpatches

from gerador_graficos_base import GeradorGraficosBase, CORES_PRECIPITACAO
from logger_sistema import configurar_logger

logger = configurar_logger("GraficosEspaciais")


class GraficosEspaciais(GeradorGraficosBase):
    """Gráficos de mapas e campos espaciais."""

    def grafico_01_mapa_precipitacao_media(self, lats, lons, precipitacao, municipios=None):
        """Gráfico 1: Mapa de precipitação média anual do Paraná."""
        fig, ax = self.criar_figura(figsize=(12, 10))
        
        im = ax.scatter(lons, lats, c=precipitacao, cmap=CORES_PRECIPITACAO,
                       s=60, edgecolor="gray", linewidth=0.3, zorder=5)
        
        cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cbar.set_label("Precipitação Média (mm/ano)", fontsize=12)
        
        if municipios is not None:
            for m in municipios[:20]:
                ax.annotate(m.get("nome", ""), (m.get("longitude", 0), m.get("latitude", 0)),
                          fontsize=6, alpha=0.7, ha="center")
        
        ax.set_xlabel("Longitude (°W)", fontsize=12)
        ax.set_ylabel("Latitude (°S)", fontsize=12)
        ax.set_title("Precipitação Média Anual - Estado do Paraná", fontsize=14, fontweight="bold")
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "01_mapa_precipitacao_media", "mapas")

    def grafico_02_mapa_anomalias(self, lats, lons, anomalias):
        """Gráfico 2: Mapa de anomalias de precipitação."""
        fig, ax = self.criar_figura(figsize=(12, 10))
        
        vmax = max(abs(anomalias.min()), abs(anomalias.max()))
        
        im = ax.scatter(lons, lats, c=anomalias, cmap="RdBu", vmin=-vmax, vmax=vmax,
                       s=60, edgecolor="gray", linewidth=0.3, zorder=5)
        
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("Anomalia de Precipitação (mm)", fontsize=12)
        
        ax.set_xlabel("Longitude (°W)")
        ax.set_ylabel("Latitude (°S)")
        ax.set_title("Anomalias de Precipitação - Paraná", fontsize=14, fontweight="bold")
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "02_mapa_anomalias", "mapas")

    def grafico_03_campo_vento(self, lats, lons, u, v, velocidade):
        """Gráfico 3: Campo de vento com vetores."""
        fig, ax = self.criar_figura(figsize=(12, 10))
        
        im = ax.scatter(lons, lats, c=velocidade, cmap="YlOrRd", s=40, alpha=0.6, zorder=4)
        
        # Vetores (subsample)
        step = max(1, len(lats) // 100)
        ax.quiver(lons[::step], lats[::step], u[::step], v[::step],
                 color="darkblue", alpha=0.7, scale=50, width=0.003, zorder=5)
        
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("Velocidade do Vento (m/s)", fontsize=12)
        
        ax.set_xlabel("Longitude (°W)")
        ax.set_ylabel("Latitude (°S)")
        ax.set_title("Campo de Vento - Paraná", fontsize=14, fontweight="bold")
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "03_campo_vento", "mapas")

    def grafico_04_mapa_temperatura(self, lats, lons, temperatura):
        """Gráfico 4: Mapa de temperatura média."""
        fig, ax = self.criar_figura(figsize=(12, 10))
        
        im = ax.scatter(lons, lats, c=temperatura, cmap="RdYlBu_r",
                       s=60, edgecolor="gray", linewidth=0.3, zorder=5)
        
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("Temperatura Média (°C)", fontsize=12)
        
        ax.set_xlabel("Longitude (°W)")
        ax.set_ylabel("Latitude (°S)")
        ax.set_title("Temperatura Média - Paraná", fontsize=14, fontweight="bold")
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "04_mapa_temperatura", "mapas")

    def grafico_05_mapa_elevacao(self, lats, lons, elevacao):
        """Gráfico 5: Mapa topográfico."""
        fig, ax = self.criar_figura(figsize=(12, 10))
        
        im = ax.scatter(lons, lats, c=elevacao, cmap="terrain",
                       s=60, edgecolor="gray", linewidth=0.3, zorder=5)
        
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("Elevação (m)", fontsize=12)
        
        ax.set_xlabel("Longitude (°W)")
        ax.set_ylabel("Latitude (°S)")
        ax.set_title("Topografia do Paraná", fontsize=14, fontweight="bold")
        self.adicionar_marca_dagua(fig)
        
        return self.salvar_grafico(fig, "05_mapa_elevacao", "mapas")
