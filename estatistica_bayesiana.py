# -*- coding: utf-8 -*-
"""
Módulo 23 - Estatística Bayesiana
Autor: Luiz Tiago Wilcke
Descrição: Inferência bayesiana com MCMC para parâmetros de precipitação

    P(θ|D) ∝ P(D|θ) · P(θ)    (Teorema de Bayes)
"""

import numpy as np
from scipy import stats
from configuracao import PARAMETROS_ESTATISTICOS
from logger_sistema import configurar_logger

logger = configurar_logger("EstatisticaBayesiana")


class EstatisticaBayesiana:
    """Inferência bayesiana para modelos de precipitação."""

    def __init__(self):
        self.n_amostras = PARAMETROS_ESTATISTICOS["numero_amostras_mcmc"]
        self.burn_in = PARAMETROS_ESTATISTICOS["burn_in_mcmc"]
        self.n_cadeias = PARAMETROS_ESTATISTICOS["numero_cadeias_mcmc"]
        self.semente = PARAMETROS_ESTATISTICOS["semente_aleatoria"]

    def metropolis_hastings(self, log_verossimilhanca, log_priori, theta_inicial,
                            proposta_sigma, n_iteracoes=None):
        """
        Algoritmo Metropolis-Hastings para amostragem MCMC.
        
        1. Propor θ* ~ N(θ_atual, σ_proposta)
        2. Calcular razão: r = P(θ*|D) / P(θ_atual|D)
        3. Aceitar com P(aceitar) = min(1, r)
        """
        if n_iteracoes is None:
            n_iteracoes = self.n_amostras
        
        np.random.seed(self.semente)
        
        n_params = len(theta_inicial)
        amostras = np.zeros((n_iteracoes, n_params))
        amostras[0] = theta_inicial
        aceitos = 0
        
        log_posterior_atual = log_verossimilhanca(theta_inicial) + log_priori(theta_inicial)
        
        for i in range(1, n_iteracoes):
            # Proposta
            theta_proposto = amostras[i-1] + np.random.normal(0, proposta_sigma, n_params)
            
            # Log-posterior da proposta
            log_posterior_proposto = log_verossimilhanca(theta_proposto) + log_priori(theta_proposto)
            
            # Razão de aceitação (em log)
            log_razao = log_posterior_proposto - log_posterior_atual
            
            # Aceitar/rejeitar
            if np.log(np.random.uniform()) < log_razao:
                amostras[i] = theta_proposto
                log_posterior_atual = log_posterior_proposto
                aceitos += 1
            else:
                amostras[i] = amostras[i-1]
        
        taxa_aceitacao = aceitos / n_iteracoes
        logger.info(f"MCMC concluído: taxa de aceitação = {taxa_aceitacao:.3f}")
        
        # Remover burn-in
        amostras_finais = amostras[self.burn_in:]
        
        return {"amostras": amostras_finais, "taxa_aceitacao": taxa_aceitacao,
                "todas_amostras": amostras}

    def modelo_precipitacao_gamma(self, dados_precipitacao):
        """
        Modelo bayesiano para precipitação com distribuição Gamma:
        
        P(x|α,β) = Gamma(α,β)
        Priori: α ~ Exp(1), β ~ Exp(0.1)
        """
        dados = np.asarray(dados_precipitacao)
        dados_positivos = dados[dados > 0]
        
        if len(dados_positivos) < 10:
            logger.warning("Poucos dados positivos para modelo Gamma")
            return None
        
        def log_verossimilhanca(theta):
            alpha, beta = theta
            if alpha <= 0 or beta <= 0:
                return -np.inf
            try:
                return np.sum(stats.gamma.logpdf(dados_positivos, a=alpha, scale=beta))
            except Exception:
                return -np.inf
        
        def log_priori(theta):
            alpha, beta = theta
            if alpha <= 0 or beta <= 0:
                return -np.inf
            return stats.expon.logpdf(alpha, scale=1) + stats.expon.logpdf(beta, scale=10)
        
        # Estimativa inicial (método dos momentos)
        media = dados_positivos.mean()
        variancia = dados_positivos.var()
        alpha_init = media**2 / variancia if variancia > 0 else 1
        beta_init = variancia / media if media > 0 else 1
        
        resultado = self.metropolis_hastings(
            log_verossimilhanca, log_priori,
            theta_inicial=np.array([alpha_init, beta_init]),
            proposta_sigma=np.array([0.1, 0.5])
        )
        
        amostras = resultado["amostras"]
        resultado["parametros_posteriori"] = {
            "alpha_media": np.mean(amostras[:, 0]),
            "alpha_std": np.std(amostras[:, 0]),
            "beta_media": np.mean(amostras[:, 1]),
            "beta_std": np.std(amostras[:, 1]),
            "alpha_ic95": np.percentile(amostras[:, 0], [2.5, 97.5]),
            "beta_ic95": np.percentile(amostras[:, 1], [2.5, 97.5]),
        }
        
        # Probabilidade de chuva
        resultado["probabilidade_chuva"] = len(dados_positivos) / len(dados)
        
        return resultado

    def modelo_ocorrencia_chuva(self, serie_binaria):
        """
        Modelo bayesiano para ocorrência de chuva (Bernoulli):
        
        P(chuva|p) = Bernoulli(p)
        Priori: p ~ Beta(α₀, β₀)
        Posteriori: p | dados ~ Beta(α₀ + n₁, β₀ + n₀)
        """
        serie = np.asarray(serie_binaria)
        n_chuva = serie.sum()
        n_seco = len(serie) - n_chuva
        
        # Priori não-informativa
        alpha_0 = 1
        beta_0 = 1
        
        # Posteriori (solução analítica!)
        alpha_post = alpha_0 + n_chuva
        beta_post = beta_0 + n_seco
        
        media_post = alpha_post / (alpha_post + beta_post)
        intervalo_credivel = stats.beta.ppf([0.025, 0.975], alpha_post, beta_post)
        
        return {"probabilidade_media": media_post,
                "alpha_posteriori": alpha_post,
                "beta_posteriori": beta_post,
                "ic_95": intervalo_credivel}

    def calcular_bic_dic(self, log_verossimilhanca, amostras, n_dados):
        """Calcula BIC e DIC para comparação de modelos."""
        theta_medio = amostras.mean(axis=0)
        log_lik_media = log_verossimilhanca(theta_medio)
        
        # BIC
        k = amostras.shape[1]
        BIC = -2 * log_lik_media + k * np.log(n_dados)
        
        # DIC
        log_liks = np.array([log_verossimilhanca(s) for s in amostras])
        D_media = -2 * log_liks.mean()
        D_theta_media = -2 * log_lik_media
        pD = D_media - D_theta_media
        DIC = D_media + pD
        
        return {"BIC": BIC, "DIC": DIC, "pD": pD}

    def diagnostico_convergencia(self, amostras):
        """Diagnóstico de convergência: R-hat de Gelman-Rubin."""
        n = len(amostras)
        meio = n // 2
        cadeia1 = amostras[:meio]
        cadeia2 = amostras[meio:]
        
        media1 = cadeia1.mean(axis=0)
        media2 = cadeia2.mean(axis=0)
        media_geral = amostras.mean(axis=0)
        
        W = 0.5 * (cadeia1.var(axis=0) + cadeia2.var(axis=0))
        B = meio * ((media1 - media_geral)**2 + (media2 - media_geral)**2)
        
        var_post = ((meio - 1) / meio) * W + (1 / meio) * B
        R_hat = np.sqrt(var_post / (W + 1e-10))
        
        convergiu = np.all(R_hat < 1.1)
        return {"R_hat": R_hat, "convergiu": convergiu}
