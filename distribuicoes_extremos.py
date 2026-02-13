# -*- coding: utf-8 -*-
"""
Módulo 24 - Distribuições de Valores Extremos
Autor: Luiz Tiago Wilcke
Descrição: Teoria de Valores Extremos (GEV, GPD) para chuvas intensas

    GEV: F(x) = exp{-[1 + ξ(x-μ)/σ]^(-1/ξ)}
    GPD: F(x) = 1 - [1 + ξ(x-u)/σ]^(-1/ξ)
"""

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from logger_sistema import configurar_logger

logger = configurar_logger("DistribuicoesExtremos")


class DistribuicoesExtremos:
    """Análise de valores extremos para precipitação."""

    def ajustar_gev(self, maximos_anuais):
        """
        Ajusta distribuição GEV (Generalized Extreme Value) aos máximos anuais.
        """
        dados = np.asarray(maximos_anuais)
        dados = dados[~np.isnan(dados)]
        
        parametros = stats.genextreme.fit(dados)
        c, loc, scale = parametros
        
        ks_stat, ks_pvalue = stats.kstest(dados, "genextreme", args=parametros)
        
        resultado = {
            "xi": -c, "mu": loc, "sigma": scale,
            "ks_estatistica": ks_stat, "ks_p_valor": ks_pvalue,
            "tipo": "Fréchet (ξ>0)" if -c > 0 else ("Gumbel (ξ≈0)" if abs(c) < 0.1 else "Weibull (ξ<0)")
        }
        
        logger.info(f"GEV ajustada: ξ={-c:.4f}, μ={loc:.2f}, σ={scale:.2f}, tipo={resultado['tipo']}")
        return resultado

    def ajustar_gpd(self, excessos, limiar):
        """
        Ajusta GPD (Generalized Pareto Distribution) aos excessos sobre um limiar.
        """
        dados = np.asarray(excessos)
        dados = dados[dados > limiar] - limiar
        
        if len(dados) < 10:
            logger.warning("Poucos dados acima do limiar para GPD")
            return None
        
        parametros = stats.genpareto.fit(dados, floc=0)
        c, loc, scale = parametros
        
        return {"xi": c, "sigma": scale, "limiar": limiar,
                "n_excessos": len(dados), "taxa_excedencia": len(dados) / len(excessos)}

    def nivel_retorno(self, parametros_gev, periodo_retorno):
        """
        Calcula o nível de retorno:
        x_T = μ + (σ/ξ) · {[-ln(1-1/T)]^(-ξ) - 1}
        """
        xi = parametros_gev["xi"]
        mu = parametros_gev["mu"]
        sigma = parametros_gev["sigma"]
        
        yp = -np.log(1 - 1/periodo_retorno)
        
        if abs(xi) < 1e-6:
            return mu - sigma * np.log(yp)
        else:
            return mu + (sigma / xi) * (yp**(-xi) - 1)

    def calcular_periodos_retorno(self, parametros_gev, periodos=[2, 5, 10, 25, 50, 100]):
        """Calcula níveis de retorno para vários períodos."""
        resultado = {}
        for T in periodos:
            resultado[f"{T}_anos"] = round(self.nivel_retorno(parametros_gev, T), 1)
        logger.info(f"Níveis de retorno: {resultado}")
        return resultado

    def selecionar_limiar_gpd(self, dados, percentis=np.arange(0.9, 0.99, 0.01)):
        """Seleciona o limiar ótimo para GPD via mean residual life plot."""
        dados = np.sort(np.asarray(dados))
        limiares = np.percentile(dados, percentis * 100)
        medias_excesso = []
        
        for u in limiares:
            excessos = dados[dados > u] - u
            if len(excessos) > 5:
                medias_excesso.append(excessos.mean())
            else:
                medias_excesso.append(np.nan)
        
        return limiares, np.array(medias_excesso)

    def teste_mann_kendall_extremos(self, serie_maximos):
        """Teste de tendência de Mann-Kendall para máximos anuais."""
        n = len(serie_maximos)
        s = 0
        for i in range(n - 1):
            for j in range(i + 1, n):
                diff = serie_maximos[j] - serie_maximos[i]
                if diff > 0:
                    s += 1
                elif diff < 0:
                    s -= 1
        
        var_s = n * (n - 1) * (2 * n + 5) / 18
        
        if s > 0:
            z = (s - 1) / np.sqrt(var_s)
        elif s < 0:
            z = (s + 1) / np.sqrt(var_s)
        else:
            z = 0
        
        p_valor = 2 * (1 - stats.norm.cdf(abs(z)))
        
        return {"S": s, "Z": z, "p_valor": p_valor,
                "tendencia": "crescente" if z > 0 else "decrescente",
                "significativa": p_valor < 0.05}
