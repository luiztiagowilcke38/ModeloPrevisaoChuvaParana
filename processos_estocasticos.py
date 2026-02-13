# -*- coding: utf-8 -*-
"""
Módulo 28 - Processos Estocásticos
Autor: Luiz Tiago Wilcke
Descrição: Cadeias de Markov, campos aleatórios, processos de Poisson
"""

import numpy as np
from scipy import stats
from logger_sistema import configurar_logger

logger = configurar_logger("ProcessosEstocasticos")


class ProcessosEstocasticos:
    """Modelos estocásticos para precipitação."""

    def cadeia_markov_chuva(self, serie_binaria):
        """
        Cadeia de Markov de 1ª ordem para ocorrência de chuva.
        Estados: 0=seco, 1=chuvoso
        
        P = [[P(seco|seco), P(chuva|seco)],
             [P(seco|chuva), P(chuva|chuva)]]
        """
        serie = np.asarray(serie_binaria, dtype=int)
        n = len(serie) - 1
        
        transicoes = np.zeros((2, 2))
        for i in range(n):
            transicoes[serie[i], serie[i+1]] += 1
        
        # Normalizar
        P = np.zeros((2, 2))
        for i in range(2):
            total = transicoes[i].sum()
            if total > 0:
                P[i] = transicoes[i] / total
        
        # Probabilidade estacionária
        # π = π·P → resolver sistema
        A = np.array([[P[0,0]-1, P[1,0]], [1, 1]])
        b = np.array([0, 1])
        try:
            pi_estacionaria = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            pi_estacionaria = np.array([0.5, 0.5])
        
        logger.info(f"Cadeia de Markov: P(chuva|seco)={P[0,1]:.3f}, P(chuva|chuva)={P[1,1]:.3f}")
        
        return {"matriz_transicao": P, "probabilidade_estacionaria": pi_estacionaria,
                "contagem_transicoes": transicoes}

    def simular_cadeia_markov(self, P, estado_inicial, n_passos):
        """Simula uma cadeia de Markov."""
        estados = [estado_inicial]
        for _ in range(n_passos):
            p_transicao = P[estados[-1]]
            proximo = np.random.choice(len(p_transicao), p=p_transicao)
            estados.append(proximo)
        return np.array(estados)

    def processo_poisson_chuva(self, serie_precipitacao, limiar=0.1):
        """
        Modela eventos de chuva como processo de Poisson.
        
        P(N=k) = (λt)^k · e^{-λt} / k!
        """
        serie = np.asarray(serie_precipitacao)
        eventos = (serie > limiar).astype(int)
        
        # Taxa média (eventos/dia)
        lambda_media = eventos.mean()
        
        # Tempos entre eventos
        indices_chuva = np.where(eventos == 1)[0]
        tempos_entre = np.diff(indices_chuva) if len(indices_chuva) > 1 else np.array([1])
        
        # Ajustar distribuição exponencial aos tempos entre eventos
        loc, scale = stats.expon.fit(tempos_entre, floc=0)
        
        # Teste KS
        ks_stat, ks_pval = stats.kstest(tempos_entre, "expon", args=(0, scale))
        
        return {"lambda": lambda_media, "tempo_medio_entre_eventos": scale,
                "ks_estatistica": ks_stat, "ks_p_valor": ks_pval,
                "e_poisson": ks_pval > 0.05}

    def campo_aleatorio_gaussiano(self, coordenadas, media, variancia, alcance, n_realizacoes=1):
        """
        Gera realizações de um campo aleatório Gaussiano.
        C(h) = σ² · exp(-h/a) (covariância exponencial)
        """
        from scipy.spatial.distance import cdist
        
        n = len(coordenadas)
        distancias = cdist(coordenadas, coordenadas)
        
        # Matriz de covariância
        C = variancia * np.exp(-distancias / alcance)
        C += np.eye(n) * 1e-6  # regularização
        
        # Decomposição de Cholesky
        L = np.linalg.cholesky(C)
        
        realizacoes = []
        for _ in range(n_realizacoes):
            z = np.random.normal(0, 1, n)
            campo = media + L @ z
            realizacoes.append(campo)
        
        return np.array(realizacoes)

    def modelo_chuva_markov_gamma(self, serie_precipitacao, limiar=0.1):
        """
        Modelo híbrido Markov-Gamma:
        - Cadeia de Markov para ocorrência
        - Distribuição Gamma para intensidade (quando chove)
        """
        serie = np.asarray(serie_precipitacao)
        binaria = (serie > limiar).astype(int)
        
        # Parte Markov
        resultado_markov = self.cadeia_markov_chuva(binaria)
        
        # Parte Gamma (intensidade)
        intensidades = serie[serie > limiar]
        if len(intensidades) > 5:
            alpha, loc, beta = stats.gamma.fit(intensidades, floc=0)
        else:
            alpha, beta = 1.0, 5.0
        
        return {"markov": resultado_markov,
                "gamma_alpha": alpha, "gamma_beta": beta,
                "intensidade_media": intensidades.mean() if len(intensidades) > 0 else 0}

    def simular_chuva_markov_gamma(self, parametros, n_dias):
        """Simula série de precipitação usando modelo Markov-Gamma."""
        P = parametros["markov"]["matriz_transicao"]
        alpha = parametros["gamma_alpha"]
        beta = parametros["gamma_beta"]
        
        estados = self.simular_cadeia_markov(P, 0, n_dias)
        precipitacao = np.zeros(n_dias + 1)
        
        for i in range(len(estados)):
            if estados[i] == 1:
                precipitacao[i] = np.random.gamma(alpha, beta)
        
        return precipitacao
