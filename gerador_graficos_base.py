# -*- coding: utf-8 -*-
"""
Módulo 37 - Gerador de Gráficos Base
Autor: Luiz Tiago Wilcke
Descrição: Configuração base e utilitários para geração de gráficos
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap

from configuracao import DIRETORIO_GRAFICOS, PARAMETROS_VISUALIZACAO
from logger_sistema import configurar_logger

logger = configurar_logger("GeradorGraficosBase")

# Configuração global
plt.rcParams.update({
    "figure.figsize": tuple(PARAMETROS_VISUALIZACAO["tamanho_figura"]),
    "figure.dpi": PARAMETROS_VISUALIZACAO["dpi"],
    "font.size": PARAMETROS_VISUALIZACAO["tamanho_fonte"],
    "font.family": "serif",
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.3,
    "savefig.bbox": "tight",
    "savefig.dpi": PARAMETROS_VISUALIZACAO["dpi"],
})

# Paleta de cores personalizada para precipitação
CORES_PRECIPITACAO = LinearSegmentedColormap.from_list(
    "precipitacao", [
        "#FFFFFF", "#E0F7FA", "#80DEEA", "#26C6DA",
        "#00ACC1", "#00838F", "#006064",
        "#FFEB3B", "#FF9800", "#F44336", "#B71C1C"
    ], N=256
)


class GeradorGraficosBase:
    """Classe base para geração de gráficos profissionais."""

    def __init__(self):
        os.makedirs(DIRETORIO_GRAFICOS, exist_ok=True)
        self.cores = PARAMETROS_VISUALIZACAO["esquema_cores"]
        self.dpi = PARAMETROS_VISUALIZACAO["dpi"]
        self.formato = PARAMETROS_VISUALIZACAO["formato_saida"]
        self.graficos_gerados = []

    def salvar_grafico(self, fig, nome, subdiretorio=""):
        """Salva gráfico e registra."""
        caminho = os.path.join(DIRETORIO_GRAFICOS, subdiretorio)
        os.makedirs(caminho, exist_ok=True)
        arquivo = os.path.join(caminho, f"{nome}.{self.formato}")
        fig.savefig(arquivo, dpi=self.dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        self.graficos_gerados.append(arquivo)
        logger.info(f"Gráfico salvo: {arquivo}")
        return arquivo

    def criar_figura(self, nrows=1, ncols=1, figsize=None, titulo=None):
        """Cria figura com estilo padronizado."""
        if figsize is None:
            figsize = tuple(PARAMETROS_VISUALIZACAO["tamanho_figura"])
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
        if titulo:
            fig.suptitle(titulo, fontsize=16, fontweight="bold", y=1.02)
        return fig, axes

    def adicionar_legenda(self, ax, loc="best"):
        """Adiciona legenda formatada."""
        ax.legend(loc=loc, framealpha=0.9, edgecolor="gray", fontsize=9)

    def formatar_eixo_data(self, ax, formato="%b/%Y"):
        """Formata eixo x para datas."""
        ax.xaxis.set_major_formatter(mdates.DateFormatter(formato))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    def adicionar_marca_dagua(self, fig, texto="Modelo Meteorológico Paraná"):
        """Adiciona marca d'água ao gráfico."""
        fig.text(0.5, 0.5, texto, fontsize=30, color="gray",
                ha="center", va="center", alpha=0.08, rotation=30,
                transform=fig.transFigure)

    def listar_graficos(self):
        """Lista todos os gráficos gerados."""
        return self.graficos_gerados
