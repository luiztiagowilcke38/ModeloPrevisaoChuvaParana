# -*- coding: utf-8 -*-
"""
Módulo 49 - Pipeline de Previsão
Autor: Luiz Tiago Wilcke
Descrição: Pipeline completo de previsão: coleta → processamento → features → modelo → resultado
"""

import os
import numpy as np
import pandas as pd

from gerador_features import GeradorFeatures
from validador_dados import ValidadorDados
from analise_pca import AnalisePCA
from modelo_estatistico_integrado import ModeloEstatisticoIntegrado
from modelo_ml_integrado import ModeloMLIntegrado
from filtro_kalman import FiltroKalman
from avaliador_modelos import AvaliadorModelos
from configuracao import DIRETORIO_RESULTADOS
from logger_sistema import configurar_logger

logger = configurar_logger("PipelinePrevisao")


class PipelinePrevisao:
    """Pipeline completo de previsão de precipitação."""

    def __init__(self):
        self.gerador_features = GeradorFeatures()
        self.validador = ValidadorDados()
        self.pca = AnalisePCA()
        self.modelo_estatistico = ModeloEstatisticoIntegrado()
        self.modelo_ml = ModeloMLIntegrado()
        self.avaliador = AvaliadorModelos()
        os.makedirs(DIRETORIO_RESULTADOS, exist_ok=True)

    def executar(self, df_dados, coluna_alvo="precipitacao"):
        """Executa o pipeline completo de previsão."""
        resultados = {}
        
        # 1. Validação
        logger.info("=== ETAPA 1: Validação de Dados ===")
        relatorio_validacao = self.validador.validar(df_dados)
        resultados["validacao"] = relatorio_validacao
        
        # 2. Feature Engineering
        logger.info("=== ETAPA 2: Engenharia de Features ===")
        df_features = self.gerador_features.gerar_todas_features(df_dados)
        
        # 3. Preparar X e y
        logger.info("=== ETAPA 3: Preparação dos Dados ===")
        colunas_excluir = ["data", "municipio", "mesorregiao", coluna_alvo]
        colunas_X = [c for c in df_features.columns if c not in colunas_excluir and df_features[c].dtype in ["float64", "int64", "float32"]]
        
        X = df_features[colunas_X].fillna(0).values
        y = df_features[coluna_alvo].fillna(0).values
        
        # PCA (se muitas features)
        if X.shape[1] > 30:
            logger.info(f"PCA: {X.shape[1]} features → reduzindo...")
            resultado_pca = self.pca.ajustar(X)
            X_pca = resultado_pca["componentes"]
            resultados["pca"] = {
                "n_componentes": resultado_pca["n_componentes"],
                "variancia_explicada": resultado_pca["variancia_cumulativa"][-1],
            }
            logger.info(f"PCA: {X.shape[1]} → {X_pca.shape[1]} features")
        else:
            X_pca = X
        
        # 4. Análise Estatística
        logger.info("=== ETAPA 4: Análise Estatística ===")
        serie_precip = df_dados[coluna_alvo].dropna().values
        resultados["estatistico"] = self.modelo_estatistico.analise_completa(serie_precip)
        
        # 5. Modelos de ML
        logger.info("=== ETAPA 5: Modelos de Machine Learning ===")
        resultados["ml"] = self.modelo_ml.treinar_todos(X_pca, y)
        
        # 6. Filtro de Kalman
        logger.info("=== ETAPA 6: Filtro de Kalman ===")
        try:
            kf = FiltroKalman(n_estados=1, n_observacoes=1)
            kf.configurar(F=np.array([[1]]), H=np.array([[1]]))
            resultado_kf = kf.filtrar(y[:, np.newaxis] if y.ndim == 1 else y)
            resultados["kalman"] = {
                "estados_filtrados": resultado_kf["estados"].flatten(),
                "log_verossimilhanca": resultado_kf["log_verossimilhanca"]
            }
        except Exception as e:
            logger.warning(f"Kalman falhou: {e}")
        
        # 7. Previsão combinada
        logger.info("=== ETAPA 7: Previsão Combinada ===")
        previsoes = {}
        
        # Previsão SARIMA
        try:
            prev_stat = self.modelo_estatistico.gerar_previsao_estatistica(
                resultados["estatistico"], n_dias=15
            )
            previsoes.update(prev_stat)
        except Exception:
            pass
        
        resultados["previsoes"] = previsoes
        resultados["features_utilizadas"] = colunas_X
        
        # Salvar resultados
        caminho = os.path.join(DIRETORIO_RESULTADOS, "resultados_previsao.npz")
        try:
            np.savez_compressed(caminho, y_real=y, **{k: v for k, v in resultados["ml"].get("previsoes_teste", {}).items() if isinstance(v, np.ndarray)})
        except Exception:
            pass
        
        logger.info("Pipeline de previsão concluído")
        return resultados
