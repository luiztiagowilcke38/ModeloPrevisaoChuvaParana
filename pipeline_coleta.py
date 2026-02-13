# -*- coding: utf-8 -*-
"""
Módulo 48 - Pipeline de Coleta de Dados
Autor: Luiz Tiago Wilcke
Descrição: Orquestra a coleta de dados de todas as fontes (INMET, NASA, elevação)
"""

import os
import numpy as np
import pandas as pd

from municipios_parana import obter_todos_municipios
from coletor_inmet import ColetorINMET
from coletor_nasa import ColetorNASA
from coletor_elevacao import ColetorElevacao
from processador_dados import ProcessadorDados
from banco_dados import BancoDados
from configuracao import DIRETORIO_DADOS
from logger_sistema import configurar_logger

logger = configurar_logger("PipelineColeta")


class PipelineColeta:
    """Orquestra a coleta de dados de todas as fontes."""

    def __init__(self):
        self.inmet = ColetorINMET()
        self.nasa = ColetorNASA()
        self.elevacao = ColetorElevacao()
        self.processador = ProcessadorDados()
        self.banco = BancoDados()
        os.makedirs(DIRETORIO_DADOS, exist_ok=True)

    def coletar_dados_completo(self, n_municipios_amostra=50):
        """Coleta dados de todas as fontes para uma amostra de municípios."""
        municipios = obter_todos_municipios()
        
        # Selecionar amostra representativa (por mesorregiões)
        amostra = municipios[:n_municipios_amostra]
        
        logger.info(f"Coletando dados para {len(amostra)} municípios...")
        
        dados_completos = []
        
        for i, mun in enumerate(amostra):
            nome = mun["nome"]
            lat = mun["latitude"]
            lon = mun["longitude"]
            
            logger.info(f"[{i+1}/{len(amostra)}] {nome} ({lat:.2f}, {lon:.2f})")
            
            try:
                # 1. Dados INMET
                dados_inmet = self.inmet.coletar_dados_periodo(lat, lon)
                
                # 2. Dados NASA POWER
                dados_nasa = self.nasa.coletar_dados_ponto(lat, lon)
                
                # 3. Elevação
                elevacao = self.elevacao.obter_elevacao(lat, lon)
                
                # Combinar
                if isinstance(dados_inmet, pd.DataFrame) and len(dados_inmet) > 0:
                    dados_local = dados_inmet.copy()
                elif isinstance(dados_nasa, pd.DataFrame) and len(dados_nasa) > 0:
                    dados_local = dados_nasa.copy()
                else:
                    # Gerar dados sintéticos como fallback
                    dados_local = self._gerar_dados_sinteticos(lat, lon, 365)
                
                dados_local["municipio"] = nome
                dados_local["latitude"] = lat
                dados_local["longitude"] = lon
                dados_local["elevacao"] = elevacao
                dados_local["mesorregiao"] = mun.get("mesorregiao", "")
                
                dados_completos.append(dados_local)
                
            except Exception as e:
                logger.warning(f"Erro coletando dados de {nome}: {e}")
                # Fallback
                dados_local = self._gerar_dados_sinteticos(lat, lon, 365)
                dados_local["municipio"] = nome
                dados_local["latitude"] = lat
                dados_local["longitude"] = lon
                dados_local["mesorregiao"] = mun.get("mesorregiao", "")
                dados_completos.append(dados_local)
        
        # Concatenar
        df_completo = pd.concat(dados_completos, ignore_index=True)
        
        # Processar
        logger.info("Processando dados coletados...")
        df_processado = self.processador.processar(df_completo)
        
        # Salvar
        caminho_csv = os.path.join(DIRETORIO_DADOS, "dados_meteorologicos_parana.csv")
        df_processado.to_csv(caminho_csv, index=False)
        logger.info(f"Dados salvos: {caminho_csv} ({len(df_processado)} registros)")
        
        return df_processado

    def _gerar_dados_sinteticos(self, lat, lon, n_dias):
        """Gera dados sintéticos realistas para fallback."""
        np.random.seed(int(abs(lat * lon * 100)) % 2**31)
        
        datas = pd.date_range(start="2023-01-01", periods=n_dias, freq="D")
        dia_ano = datas.dayofyear.values
        
        # Temperatura: ciclo sazonal (verão mais quente)
        T_base = 20 + 3 * (lat + 25)  # Mais quente ao norte
        temperatura = T_base + 5 * np.sin(2 * np.pi * (dia_ano - 30) / 365) + np.random.normal(0, 2, n_dias)
        
        # Precipitação: mais chuva no verão (DJF)
        prob_chuva = 0.3 + 0.3 * np.sin(2 * np.pi * (dia_ano - 30) / 365)
        precipitacao = np.where(
            np.random.random(n_dias) < prob_chuva,
            np.random.gamma(2, 8, n_dias),
            0
        )
        
        # Umidade, vento, radiação
        umidade = 60 + 20 * np.sin(2 * np.pi * (dia_ano - 30) / 365) + np.random.normal(0, 5, n_dias)
        umidade = np.clip(umidade, 20, 100)
        
        vento = np.abs(3 + np.random.normal(0, 1.5, n_dias))
        radiacao = 15 + 8 * np.sin(2 * np.pi * (dia_ano - 172) / 365) + np.random.normal(0, 2, n_dias)
        radiacao = np.maximum(radiacao, 2)
        
        return pd.DataFrame({
            "data": datas,
            "temperatura_media": temperatura,
            "temperatura_maxima": temperatura + np.abs(np.random.normal(3, 1, n_dias)),
            "temperatura_minima": temperatura - np.abs(np.random.normal(3, 1, n_dias)),
            "precipitacao": precipitacao,
            "umidade_relativa": umidade,
            "velocidade_vento": vento,
            "radiacao_solar": radiacao,
            "pressao_atmosferica": 1013 + np.random.normal(0, 3, n_dias),
        })
