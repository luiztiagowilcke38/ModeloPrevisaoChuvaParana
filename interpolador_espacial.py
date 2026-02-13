# -*- coding: utf-8 -*-
"""
Módulo 11 - Interpolador Espacial
Autor: Luiz Tiago Wilcke
Descrição: Interpolação espacial (Kriging, IDW) para estender dados de estações a todo o estado
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.optimize import curve_fit
from scipy.interpolate import RBFInterpolator

from logger_sistema import configurar_logger
from excecoes import ErroInterpolacao

logger = configurar_logger("InterpoladorEspacial")


class InterpoladorEspacial:
    """Métodos de interpolação espacial para dados meteorológicos."""

    def __init__(self):
        self.parametros_variograma = None
        self.pontos_conhecidos = None
        self.valores_conhecidos = None

    def interpolar_idw(self, pontos_conhecidos, valores, pontos_alvo, potencia=2):
        """
        Interpolação por Distância Inversa Ponderada (IDW).
        
        z(x₀) = Σᵢ wᵢ·zᵢ / Σᵢ wᵢ
        onde wᵢ = 1/dᵢ^p
        """
        pontos_conhecidos = np.array(pontos_conhecidos)
        valores = np.array(valores)
        pontos_alvo = np.array(pontos_alvo)
        
        if pontos_alvo.ndim == 1:
            pontos_alvo = pontos_alvo.reshape(1, -1)
        
        distancias = cdist(pontos_alvo, pontos_conhecidos)
        
        # Evitar divisão por zero
        distancias = np.maximum(distancias, 1e-10)
        
        pesos = 1.0 / distancias ** potencia
        
        # Normalizar pesos
        soma_pesos = pesos.sum(axis=1, keepdims=True)
        pesos_normalizados = pesos / soma_pesos
        
        valores_interpolados = (pesos_normalizados * valores).sum(axis=1)
        
        return valores_interpolados

    def calcular_variograma_experimental(self, pontos, valores, n_bins=15):
        """
        Calcula o variograma experimental.
        
        γ(h) = 1/(2N(h)) · Σ [z(xᵢ) - z(xⱼ)]²
        
        onde h é a distância entre os pares de pontos.
        """
        pontos = np.array(pontos)
        valores = np.array(valores)
        n = len(valores)
        
        # Calcular todas as distâncias e semi-variâncias
        distancias = []
        semi_variancias = []
        
        for i in range(n):
            for j in range(i + 1, n):
                d = np.sqrt(np.sum((pontos[i] - pontos[j]) ** 2))
                sv = 0.5 * (valores[i] - valores[j]) ** 2
                distancias.append(d)
                semi_variancias.append(sv)
        
        distancias = np.array(distancias)
        semi_variancias = np.array(semi_variancias)
        
        # Binning
        dist_max = np.percentile(distancias, 75)
        bins = np.linspace(0, dist_max, n_bins + 1)
        
        h_medio = []
        gamma_medio = []
        n_pares = []
        
        for k in range(n_bins):
            mascara = (distancias >= bins[k]) & (distancias < bins[k + 1])
            if mascara.sum() > 0:
                h_medio.append(distancias[mascara].mean())
                gamma_medio.append(semi_variancias[mascara].mean())
                n_pares.append(mascara.sum())
        
        return np.array(h_medio), np.array(gamma_medio), np.array(n_pares)

    @staticmethod
    def _modelo_esferico(h, patamar, alcance, pepita):
        """Modelo esférico de variograma."""
        resultado = np.where(
            h <= alcance,
            pepita + (patamar - pepita) * (1.5 * h / alcance - 0.5 * (h / alcance) ** 3),
            patamar
        )
        return resultado

    @staticmethod
    def _modelo_exponencial(h, patamar, alcance, pepita):
        """Modelo exponencial de variograma."""
        return pepita + (patamar - pepita) * (1 - np.exp(-3 * h / alcance))

    @staticmethod
    def _modelo_gaussiano(h, patamar, alcance, pepita):
        """Modelo gaussiano de variograma."""
        return pepita + (patamar - pepita) * (1 - np.exp(-3 * (h / alcance) ** 2))

    def ajustar_variograma(self, h, gamma, modelo="esferico"):
        """Ajusta um modelo teórico ao variograma experimental."""
        modelos = {
            "esferico": self._modelo_esferico,
            "exponencial": self._modelo_exponencial,
            "gaussiano": self._modelo_gaussiano,
        }
        
        func_modelo = modelos.get(modelo, self._modelo_esferico)
        
        # Estimativas iniciais
        patamar_init = np.max(gamma)
        alcance_init = h[np.argmax(gamma > 0.9 * patamar_init)] if len(h) > 0 else np.max(h) / 2
        pepita_init = gamma[0] if len(gamma) > 0 else 0
        
        try:
            parametros, _ = curve_fit(
                func_modelo, h, gamma,
                p0=[patamar_init, max(alcance_init, 0.1), pepita_init],
                bounds=([0, 0, 0], [np.inf, np.inf, np.inf]),
                maxfev=5000
            )
            self.parametros_variograma = {
                "modelo": modelo,
                "patamar": parametros[0],
                "alcance": parametros[1],
                "pepita": parametros[2],
            }
            logger.info(f"Variograma ajustado ({modelo}): patamar={parametros[0]:.3f}, "
                       f"alcance={parametros[1]:.3f}, pepita={parametros[2]:.3f}")
            return parametros
        except Exception as e:
            logger.warning(f"Erro no ajuste do variograma: {e}")
            self.parametros_variograma = {
                "modelo": modelo,
                "patamar": patamar_init,
                "alcance": alcance_init,
                "pepita": pepita_init,
            }
            return [patamar_init, alcance_init, pepita_init]

    def interpolar_kriging_ordinario(self, pontos_conhecidos, valores, pontos_alvo):
        """
        Kriging Ordinário - método geoestatístico de interpolação.
        
        Minimiza a variância do erro de estimação sob a restrição
        de que os pesos somem 1 (sem viés).
        
        z*(x₀) = Σᵢ λᵢ · z(xᵢ)
        sujeito a Σᵢ λᵢ = 1
        """
        pontos_conhecidos = np.array(pontos_conhecidos)
        valores = np.array(valores)
        pontos_alvo = np.array(pontos_alvo)
        
        if pontos_alvo.ndim == 1:
            pontos_alvo = pontos_alvo.reshape(1, -1)
        
        # Calcular variograma se não existir
        if self.parametros_variograma is None:
            h, gamma, _ = self.calcular_variograma_experimental(pontos_conhecidos, valores)
            if len(h) > 2:
                self.ajustar_variograma(h, gamma)
            else:
                return self.interpolar_idw(pontos_conhecidos, valores, pontos_alvo)
        
        n = len(pontos_conhecidos)
        p = self.parametros_variograma
        
        # Escolher função do modelo
        modelos_func = {
            "esferico": self._modelo_esferico,
            "exponencial": self._modelo_exponencial,
            "gaussiano": self._modelo_gaussiano,
        }
        func = modelos_func.get(p["modelo"], self._modelo_esferico)
        
        # Construir matriz de covariância (Kriging system)
        # C·λ = c₀  com restrição de Lagrange
        C = np.zeros((n + 1, n + 1))
        dist_conhecidos = cdist(pontos_conhecidos, pontos_conhecidos)
        C[:n, :n] = func(dist_conhecidos, p["patamar"], p["alcance"], p["pepita"])
        C[n, :n] = 1
        C[:n, n] = 1
        C[n, n] = 0
        
        # Regularização para estabilidade numérica
        C[:n, :n] += np.eye(n) * 1e-6
        
        resultados = np.zeros(len(pontos_alvo))
        variancias = np.zeros(len(pontos_alvo))
        
        for k, ponto_alvo in enumerate(pontos_alvo):
            dist_alvo = cdist(ponto_alvo.reshape(1, -1), pontos_conhecidos).flatten()
            c0 = func(dist_alvo, p["patamar"], p["alcance"], p["pepita"])
            
            b = np.zeros(n + 1)
            b[:n] = c0
            b[n] = 1
            
            try:
                lambdas = np.linalg.solve(C, b)
                resultados[k] = np.sum(lambdas[:n] * valores)
                variancias[k] = max(0, p["patamar"] - np.sum(lambdas[:n] * c0) - lambdas[n])
            except np.linalg.LinAlgError:
                resultados[k] = self.interpolar_idw(
                    pontos_conhecidos, valores, ponto_alvo.reshape(1, -1)
                )[0]
                variancias[k] = p["patamar"]
        
        return resultados, variancias

    def interpolar_rbf(self, pontos_conhecidos, valores, pontos_alvo, kernel="thin_plate_spline"):
        """Interpolação por Funções de Base Radial (RBF)."""
        pontos_conhecidos = np.array(pontos_conhecidos)
        valores = np.array(valores)
        pontos_alvo = np.array(pontos_alvo)
        
        if pontos_alvo.ndim == 1:
            pontos_alvo = pontos_alvo.reshape(1, -1)
        
        interpolador = RBFInterpolator(pontos_conhecidos, valores, kernel=kernel)
        return interpolador(pontos_alvo)

    def interpolar_campo_completo(self, estacoes_df, variavel, grade_lat, grade_lon, metodo="kriging"):
        """
        Interpola um campo meteorológico completo para uma grade regular.
        """
        pontos = estacoes_df[["latitude", "longitude"]].values
        valores = estacoes_df[variavel].values
        
        # Remover NaN
        mascara_valida = ~np.isnan(valores)
        pontos = pontos[mascara_valida]
        valores = valores[mascara_valida]
        
        if len(valores) < 3:
            raise ErroInterpolacao(f"Dados insuficientes para interpolação: {len(valores)} pontos")
        
        # Criar grade de pontos alvo
        lats, lons = np.meshgrid(grade_lat, grade_lon, indexing="ij")
        pontos_alvo = np.column_stack([lats.ravel(), lons.ravel()])
        
        if metodo == "kriging":
            resultado, _ = self.interpolar_kriging_ordinario(pontos, valores, pontos_alvo)
        elif metodo == "idw":
            resultado = self.interpolar_idw(pontos, valores, pontos_alvo)
        elif metodo == "rbf":
            resultado = self.interpolar_rbf(pontos, valores, pontos_alvo)
        else:
            resultado = self.interpolar_idw(pontos, valores, pontos_alvo)
        
        campo = resultado.reshape(len(grade_lat), len(grade_lon))
        return campo
