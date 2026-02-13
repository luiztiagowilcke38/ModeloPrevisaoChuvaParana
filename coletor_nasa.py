# -*- coding: utf-8 -*-
"""
Módulo 07 - Coletor de Dados NASA POWER
Autor: Luiz Tiago Wilcke
Descrição: Coleta dados de radiação solar, precipitação e variáveis climáticas
           da API NASA POWER para coordenadas do Paraná
"""

import requests
import pandas as pd
import numpy as np
import time
import os

from configuracao import CONFIGURACAO_COLETA, DIRETORIO_CACHE
from logger_sistema import configurar_logger
from excecoes import ErroColetaDados

logger = configurar_logger("ColetorNASA")


class ColetorNASA:
    """Coleta dados climáticos da API NASA POWER."""

    def __init__(self):
        self.url_base = CONFIGURACAO_COLETA["url_base_nasa_power"]
        self.parametros = CONFIGURACAO_COLETA["parametros_nasa"]
        self.timeout = CONFIGURACAO_COLETA["timeout_requisicao"]
        self.max_tentativas = CONFIGURACAO_COLETA["max_tentativas"]
        self.pausa = CONFIGURACAO_COLETA["pausa_entre_requisicoes"]

    def coletar_dados_ponto(self, latitude, longitude, data_inicio, data_fim):
        """
        Coleta dados NASA POWER para um ponto geográfico.
        
        Parâmetros:
            latitude: Latitude do ponto
            longitude: Longitude do ponto
            data_inicio: Data de início (str YYYYMMDD)
            data_fim: Data de fim (str YYYYMMDD)
        """
        # Verificar cache
        chave_cache = f"nasa_{latitude:.2f}_{longitude:.2f}_{data_inicio}_{data_fim}"
        arquivo_cache = os.path.join(DIRETORIO_CACHE, f"{chave_cache}.csv")
        
        if os.path.exists(arquivo_cache):
            logger.info(f"Dados NASA encontrados no cache para ({latitude}, {longitude})")
            return pd.read_csv(arquivo_cache, parse_dates=["data"])
        
        # Formatar datas
        dt_inicio = data_inicio.replace("-", "")
        dt_fim = data_fim.replace("-", "")
        
        # Parâmetros da requisição
        params = {
            "parameters": ",".join(self.parametros),
            "community": "RE",
            "longitude": longitude,
            "latitude": latitude,
            "start": dt_inicio,
            "end": dt_fim,
            "format": "JSON",
        }
        
        for tentativa in range(self.max_tentativas):
            try:
                resposta = requests.get(
                    self.url_base,
                    params=params,
                    timeout=self.timeout
                )
                
                if resposta.status_code == 200:
                    dados = resposta.json()
                    df = self._processar_resposta(dados)
                    if df is not None and len(df) > 0:
                        df.to_csv(arquivo_cache, index=False)
                        return df
                        
            except requests.exceptions.RequestException as e:
                logger.warning(f"Tentativa {tentativa + 1} falhou: {e}")
                time.sleep(self.pausa * (tentativa + 1))
        
        # Fallback com dados sintéticos
        logger.warning(f"API NASA indisponível, gerando dados sintéticos para ({latitude}, {longitude})")
        return self._gerar_dados_sinteticos(latitude, longitude, data_inicio, data_fim, arquivo_cache)

    def _processar_resposta(self, dados_json):
        """Processa resposta da API NASA POWER."""
        try:
            propriedades = dados_json.get("properties", {})
            parametros = propriedades.get("parameter", {})
            
            if not parametros:
                return None
            
            # Construir DataFrame
            registros = {}
            for param_nome, param_dados in parametros.items():
                for data_str, valor in param_dados.items():
                    if data_str not in registros:
                        registros[data_str] = {"data": pd.Timestamp(data_str)}
                    
                    valor_float = float(valor) if valor != -999 else np.nan
                    registros[data_str][self._traduzir_parametro(param_nome)] = valor_float
            
            df = pd.DataFrame(list(registros.values()))
            df = df.sort_values("data").reset_index(drop=True)
            return df
            
        except Exception as e:
            logger.error(f"Erro ao processar resposta NASA: {e}")
            return None

    def _traduzir_parametro(self, nome_original):
        """Traduz nomes de parâmetros NASA para português."""
        traducoes = {
            "PRECTOTCORR": "precipitacao_corrigida_mm",
            "T2M": "temperatura_2m_celsius",
            "T2M_MAX": "temperatura_maxima_2m",
            "T2M_MIN": "temperatura_minima_2m",
            "RH2M": "umidade_relativa_2m",
            "WS2M": "velocidade_vento_2m",
            "WD2M": "direcao_vento_2m",
            "PS": "pressao_superficie_kpa",
            "ALLSKY_SFC_SW_DWN": "radiacao_solar_incidente",
            "CLRSKY_SFC_SW_DWN": "radiacao_ceu_claro",
        }
        return traducoes.get(nome_original, nome_original.lower())

    def _gerar_dados_sinteticos(self, latitude, longitude, data_inicio, data_fim, arquivo_cache):
        """Gera dados sintéticos NASA baseados em climatologia."""
        np.random.seed(int(abs(latitude * 1000 + longitude * 100)) % 2**31)
        
        datas = pd.date_range(start=data_inicio, end=data_fim, freq="D")
        n = len(datas)
        dia_ano = np.array([d.timetuple().tm_yday for d in datas])
        fase = 2 * np.pi * dia_ano / 365.0
        
        # Fator latitudinal (norte do PR é mais quente)
        fator_lat = (latitude + 26.72) / (26.72 - 22.52) * 3.0
        
        # Temperatura
        temp_base = 20.0 + fator_lat
        temperatura = temp_base + 6 * np.cos(fase - np.pi) + np.random.normal(0, 2.5, n)
        
        # Precipitação com sazonalidade
        prob_chuva = 0.35 + 0.15 * np.cos(fase - np.pi)
        chuva_ocorre = np.random.uniform(0, 1, n) < prob_chuva
        precipitacao = np.zeros(n)
        precipitacao[chuva_ocorre] = np.random.gamma(0.8, 12.0, chuva_ocorre.sum())
        
        # Radiação solar
        radiacao = np.clip(
            280 + 120 * np.cos(fase - np.pi) + np.random.normal(0, 40, n)
            - 100 * chuva_ocorre.astype(float),
            0, 500
        )
        
        df = pd.DataFrame({
            "data": datas,
            "precipitacao_corrigida_mm": np.round(precipitacao, 1),
            "temperatura_2m_celsius": np.round(temperatura, 1),
            "temperatura_maxima_2m": np.round(temperatura + np.abs(np.random.normal(5, 1.5, n)), 1),
            "temperatura_minima_2m": np.round(temperatura - np.abs(np.random.normal(5, 1.5, n)), 1),
            "umidade_relativa_2m": np.round(np.clip(75 + np.random.normal(0, 10, n), 30, 100), 1),
            "velocidade_vento_2m": np.round(np.abs(3 + np.random.normal(0, 1.5, n)), 1),
            "direcao_vento_2m": np.round(np.mod(180 + np.random.normal(0, 60, n), 360), 0),
            "pressao_superficie_kpa": np.round(101.3 + np.random.normal(0, 0.5, n), 2),
            "radiacao_solar_incidente": np.round(radiacao, 1),
            "radiacao_ceu_claro": np.round(np.clip(radiacao * 1.3 + np.random.normal(0, 20, n), 0, 600), 1),
        })
        
        df.to_csv(arquivo_cache, index=False)
        return df

    def coletar_dados_municipios(self, lista_municipios, data_inicio, data_fim):
        """Coleta dados NASA para uma lista de municípios."""
        dados_coletados = {}
        total = len(lista_municipios)
        
        for i, mun in enumerate(lista_municipios):
            nome = mun.get("nome", f"Município {i}")
            lat = mun.get("latitude")
            lon = mun.get("longitude")
            
            if lat is None or lon is None:
                continue
            
            logger.info(f"[{i+1}/{total}] Coletando NASA POWER: {nome}")
            
            try:
                df = self.coletar_dados_ponto(lat, lon, data_inicio, data_fim)
                if df is not None and len(df) > 0:
                    dados_coletados[nome] = df
            except Exception as e:
                logger.warning(f"Erro ao coletar dados NASA para {nome}: {e}")
            
            time.sleep(self.pausa)
        
        logger.info(f"Coleta NASA finalizada: {len(dados_coletados)} municípios com dados")
        return dados_coletados
