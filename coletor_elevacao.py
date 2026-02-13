# -*- coding: utf-8 -*-
"""
Módulo 08 - Coletor de Dados de Elevação
Autor: Luiz Tiago Wilcke
Descrição: Coleta dados de elevação/topografia para os municípios do Paraná
           usando API Open-Elevation ou dados estimados
"""

import requests
import numpy as np
import pandas as pd
import os
import time

from configuracao import DIRETORIO_CACHE
from logger_sistema import configurar_logger
from excecoes import ErroColetaDados

logger = configurar_logger("ColetorElevacao")


class ColetorElevacao:
    """Coleta dados de elevação para coordenadas geográficas."""

    def __init__(self):
        self.url_api = "https://api.open-elevation.com/api/v1/lookup"
        self.cache_elevacoes = {}
        self._carregar_cache()

    def _carregar_cache(self):
        """Carrega cache de elevações se existir."""
        arquivo = os.path.join(DIRETORIO_CACHE, "elevacoes_parana.csv")
        if os.path.exists(arquivo):
            df = pd.read_csv(arquivo)
            for _, row in df.iterrows():
                chave = f"{row['latitude']:.3f}_{row['longitude']:.3f}"
                self.cache_elevacoes[chave] = row["elevacao"]
            logger.info(f"Cache de elevações carregado: {len(self.cache_elevacoes)} pontos")

    def _salvar_cache(self):
        """Salva cache de elevações."""
        registros = []
        for chave, elevacao in self.cache_elevacoes.items():
            lat, lon = chave.split("_")
            registros.append({
                "latitude": float(lat),
                "longitude": float(lon),
                "elevacao": elevacao,
            })
        df = pd.DataFrame(registros)
        arquivo = os.path.join(DIRETORIO_CACHE, "elevacoes_parana.csv")
        df.to_csv(arquivo, index=False)

    def obter_elevacao(self, latitude, longitude):
        """
        Obtém a elevação para um ponto geográfico.
        
        Retorna:
            Elevação em metros
        """
        chave = f"{latitude:.3f}_{longitude:.3f}"
        
        if chave in self.cache_elevacoes:
            return self.cache_elevacoes[chave]
        
        # Tentar API
        try:
            resposta = requests.get(
                self.url_api,
                params={"locations": f"{latitude},{longitude}"},
                timeout=10
            )
            if resposta.status_code == 200:
                dados = resposta.json()
                elevacao = dados["results"][0]["elevation"]
                self.cache_elevacoes[chave] = elevacao
                self._salvar_cache()
                return elevacao
        except Exception as e:
            logger.debug(f"API elevação indisponível: {e}")
        
        # Estimativa baseada em modelo topográfico simplificado do Paraná
        elevacao = self._estimar_elevacao_parana(latitude, longitude)
        self.cache_elevacoes[chave] = elevacao
        return elevacao

    def _estimar_elevacao_parana(self, latitude, longitude):
        """
        Estima elevação no Paraná usando modelo topográfico simplificado.
        Baseia-se nas principais featurres topográficas:
        - Litoral (~0-50m)
        - Serra do Mar (~800-1400m)
        - Primeiro Planalto (~700-1000m)
        - Segundo Planalto (~500-800m)  
        - Terceiro Planalto (~200-600m)
        """
        np.random.seed(int(abs(latitude * 100 + longitude * 100)) % 2**31)
        
        # Distância do litoral (longitude mais negativa = mais oeste = mais distante)
        dist_litoral = abs(longitude - (-48.0))  # ~48W é o litoral
        
        if dist_litoral < 0.5:
            # Litoral e serra
            if latitude < -25.8 or latitude > -24.8:
                elevacao_base = 30 + dist_litoral * 400
            else:
                elevacao_base = 50 + dist_litoral * 1200  # Serra do Mar
        elif dist_litoral < 1.5:
            # Primeiro Planalto (Curitiba e região)
            elevacao_base = 800 + np.random.uniform(-100, 150)
        elif dist_litoral < 3.0:
            # Segundo Planalto (Ponta Grossa, Guarapuava)
            elevacao_base = 600 + np.random.uniform(-100, 200)
            if latitude < -25.5:
                elevacao_base += 200  # Mais alto no sul
        else:
            # Terceiro Planalto (Londrina, Maringá, Cascavel)
            elevacao_base = 400 + np.random.uniform(-100, 200)
            # Vales de rios são mais baixos
            if longitude < -54.0:
                elevacao_base -= 200  # Próximo ao Paraná/Iguaçu
        
        # Adicionar variação aleatória
        elevacao = max(0, elevacao_base + np.random.normal(0, 50))
        return round(elevacao, 0)

    def obter_elevacoes_municipios(self, lista_municipios):
        """
        Obtém elevações para uma lista de municípios.
        
        Parâmetros:
            lista_municipios: Lista de dicionários com 'latitude' e 'longitude'
        
        Retorna:
            Lista de elevações
        """
        elevacoes = []
        total = len(lista_municipios)
        
        for i, mun in enumerate(lista_municipios):
            lat = mun.get("latitude", 0)
            lon = mun.get("longitude", 0)
            nome = mun.get("nome", "")
            
            elev = self.obter_elevacao(lat, lon)
            elevacoes.append(elev)
            
            if (i + 1) % 50 == 0:
                logger.info(f"Elevações processadas: {i+1}/{total}")
        
        self._salvar_cache()
        logger.info(f"Elevações obtidas para {len(elevacoes)} municípios")
        return elevacoes

    def gerar_grade_elevacao(self, lat_min, lat_max, lon_min, lon_max, resolucao=0.1):
        """
        Gera uma grade de elevações para o domínio especificado.
        Útil para interpolação e modelagem.
        """
        lats = np.arange(lat_min, lat_max, resolucao)
        lons = np.arange(lon_min, lon_max, resolucao)
        
        grade = np.zeros((len(lats), len(lons)))
        
        for i, lat in enumerate(lats):
            for j, lon in enumerate(lons):
                grade[i, j] = self.obter_elevacao(lat, lon)
        
        logger.info(f"Grade de elevação gerada: {grade.shape}")
        return lats, lons, grade
