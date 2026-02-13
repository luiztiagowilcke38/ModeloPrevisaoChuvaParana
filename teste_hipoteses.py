# -*- coding: utf-8 -*-
"""
Módulo 29 - Testes de Hipóteses
Autor: Luiz Tiago Wilcke
Descrição: Testes estatísticos: Mann-Kendall, Kruskal-Wallis, análise de variância
"""

import numpy as np
from scipy import stats
from logger_sistema import configurar_logger

logger = configurar_logger("TesteHipoteses")


class TesteHipoteses:
    """Testes estatísticos avançados para dados meteorológicos."""

    def teste_mann_kendall(self, serie):
        """Teste de tendência de Mann-Kendall."""
        serie = np.asarray(serie)
        serie = serie[~np.isnan(serie)]
        n = len(serie)
        s = sum(np.sign(serie[j] - serie[i]) for i in range(n-1) for j in range(i+1, n))
        var_s = n * (n - 1) * (2 * n + 5) / 18
        z = (s - np.sign(s)) / np.sqrt(var_s) if var_s > 0 else 0
        p_valor = 2 * (1 - stats.norm.cdf(abs(z)))
        return {"S": int(s), "Z": z, "p_valor": p_valor,
                "tendencia": "crescente" if z > 0 else "decrescente",
                "significativa": p_valor < 0.05}

    def teste_kruskal_wallis(self, *grupos):
        """Teste de Kruskal-Wallis (ANOVA não-paramétrica)."""
        grupos_limpos = [np.asarray(g)[~np.isnan(g)] for g in grupos if len(g) > 0]
        H, p_valor = stats.kruskal(*grupos_limpos)
        return {"H": H, "p_valor": p_valor, "significativo": p_valor < 0.05}

    def teste_anova(self, *grupos):
        """ANOVA one-way."""
        grupos_limpos = [np.asarray(g)[~np.isnan(g)] for g in grupos if len(g) > 0]
        F, p_valor = stats.f_oneway(*grupos_limpos)
        return {"F": F, "p_valor": p_valor, "significativo": p_valor < 0.05}

    def teste_kolmogorov_smirnov(self, amostra1, amostra2=None, distribuicao="norm"):
        """Teste KS (duas amostras ou contra distribuição teórica)."""
        amostra1 = np.asarray(amostra1)[~np.isnan(amostra1)]
        if amostra2 is not None:
            amostra2 = np.asarray(amostra2)[~np.isnan(amostra2)]
            D, p_valor = stats.ks_2samp(amostra1, amostra2)
        else:
            D, p_valor = stats.kstest(amostra1, distribuicao)
        return {"D": D, "p_valor": p_valor, "significativo": p_valor < 0.05}

    def teste_shapiro_wilk(self, dados):
        """Teste de normalidade de Shapiro-Wilk."""
        dados = np.asarray(dados)[~np.isnan(dados)]
        dados = dados[:5000]  # limitação do teste
        W, p_valor = stats.shapiro(dados)
        return {"W": W, "p_valor": p_valor, "normal": p_valor > 0.05}

    def teste_levene(self, *grupos):
        """Teste de Levene para homogeneidade de variâncias."""
        W, p_valor = stats.levene(*grupos)
        return {"W": W, "p_valor": p_valor, "homogeneo": p_valor > 0.05}

    def correlacao_spearman(self, x, y):
        """Correlação de Spearman (rank)."""
        rho, p_valor = stats.spearmanr(x, y, nan_policy="omit")
        return {"rho": rho, "p_valor": p_valor, "significativo": p_valor < 0.05}

    def teste_wilcoxon(self, amostra1, amostra2):
        """Teste de Wilcoxon para amostras pareadas."""
        W, p_valor = stats.wilcoxon(amostra1, amostra2)
        return {"W": W, "p_valor": p_valor, "significativo": p_valor < 0.05}

    def analise_sazonalidade(self, serie, agrupamento_mensal):
        """Testa se há diferença sazonal significativa usando Kruskal-Wallis."""
        grupos = [serie[agrupamento_mensal == m] for m in range(1, 13)]
        grupos = [g for g in grupos if len(g) > 3]
        return self.teste_kruskal_wallis(*grupos)

    def resumo_estatistico(self, dados, nome="variável"):
        """Gera resumo estatístico completo."""
        dados = np.asarray(dados, dtype=float)
        dados_limpos = dados[~np.isnan(dados)]
        
        return {
            "variavel": nome, "n": len(dados_limpos),
            "media": np.mean(dados_limpos), "mediana": np.median(dados_limpos),
            "desvio_padrao": np.std(dados_limpos), "variancia": np.var(dados_limpos),
            "minimo": np.min(dados_limpos), "maximo": np.max(dados_limpos),
            "q1": np.percentile(dados_limpos, 25), "q3": np.percentile(dados_limpos, 75),
            "assimetria": float(stats.skew(dados_limpos)),
            "curtose": float(stats.kurtosis(dados_limpos)),
            "coef_variacao": np.std(dados_limpos) / np.mean(dados_limpos) if np.mean(dados_limpos) != 0 else 0,
        }
