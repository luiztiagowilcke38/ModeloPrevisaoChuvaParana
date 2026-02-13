# -*- coding: utf-8 -*-
"""
Módulo 02 - Utilitários Gerais
Autor: Luiz Tiago Wilcke
Descrição: Funções auxiliares para conversões, formatação e validação
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import hashlib
import json
import os
import pickle

from configuracao import CONSTANTES_FISICAS


def converter_kelvin_para_celsius(temperatura_k):
    """Converte temperatura de Kelvin para Celsius."""
    return temperatura_k - 273.15


def converter_celsius_para_kelvin(temperatura_c):
    """Converte temperatura de Celsius para Kelvin."""
    return temperatura_c + 273.15


def converter_graus_para_radianos(angulo_graus):
    """Converte ângulo de graus para radianos."""
    return np.radians(angulo_graus)


def converter_radianos_para_graus(angulo_radianos):
    """Converte ângulo de radianos para graus."""
    return np.degrees(angulo_radianos)


def calcular_pressao_saturacao_vapor(temperatura_celsius):
    """
    Calcula a pressão de saturação de vapor d'água usando a equação de Tetens.
    
    Parâmetros:
        temperatura_celsius: Temperatura em °C
    
    Retorna:
        Pressão de saturação em hPa
    """
    return 6.1078 * np.exp(
        (17.27 * temperatura_celsius) / (temperatura_celsius + 237.3)
    )


def calcular_umidade_especifica(pressao_vapor, pressao_total):
    """
    Calcula a umidade específica a partir da pressão de vapor e pressão total.
    
    Parâmetros:
        pressao_vapor: Pressão parcial de vapor (Pa)
        pressao_total: Pressão total (Pa)
    
    Retorna:
        Umidade específica (kg/kg)
    """
    epsilon = CONSTANTES_FISICAS["razao_mistura_saturacao_ref"]
    return (epsilon * pressao_vapor) / (pressao_total - (1 - epsilon) * pressao_vapor)


def calcular_temperatura_potencial(temperatura_k, pressao_pa):
    """
    Calcula a temperatura potencial (θ).
    θ = T * (P₀/P)^(R/cp)
    """
    p_ref = CONSTANTES_FISICAS["pressao_referencia"]
    R_d = CONSTANTES_FISICAS["constante_gas_seco"]
    c_p = CONSTANTES_FISICAS["calor_especifico_pressao"]
    return temperatura_k * (p_ref / pressao_pa) ** (R_d / c_p)


def calcular_temperatura_potencial_equivalente(temperatura_k, pressao_pa, umidade_especifica):
    """
    Calcula a temperatura potencial equivalente (θe).
    Leva em conta o conteúdo de umidade.
    """
    L_v = CONSTANTES_FISICAS["calor_latente_vaporizacao"]
    c_p = CONSTANTES_FISICAS["calor_especifico_pressao"]
    theta = calcular_temperatura_potencial(temperatura_k, pressao_pa)
    return theta * np.exp((L_v * umidade_especifica) / (c_p * temperatura_k))


def calcular_distancia_haversine(lat1, lon1, lat2, lon2):
    """
    Calcula a distância entre dois pontos geográficos usando a fórmula de Haversine.
    
    Parâmetros:
        lat1, lon1: Latitude e longitude do ponto 1 (graus)
        lat2, lon2: Latitude e longitude do ponto 2 (graus)
    
    Retorna:
        Distância em quilômetros
    """
    R = CONSTANTES_FISICAS["raio_terra"] / 1000.0  # em km
    
    lat1_r = np.radians(lat1)
    lat2_r = np.radians(lat2)
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    
    return R * c


def normalizar_serie(serie, metodo="minmax"):
    """
    Normaliza uma série de dados.
    
    Parâmetros:
        serie: array-like com os dados
        metodo: 'minmax' (0-1), 'zscore' (média 0, desvio 1), 'robust' (mediana/IQR)
    """
    serie = np.array(serie, dtype=float)
    
    if metodo == "minmax":
        vmin = np.nanmin(serie)
        vmax = np.nanmax(serie)
        if vmax - vmin == 0:
            return np.zeros_like(serie)
        return (serie - vmin) / (vmax - vmin)
    
    elif metodo == "zscore":
        media = np.nanmean(serie)
        desvio = np.nanstd(serie)
        if desvio == 0:
            return np.zeros_like(serie)
        return (serie - media) / desvio
    
    elif metodo == "robust":
        mediana = np.nanmedian(serie)
        q1 = np.nanpercentile(serie, 25)
        q3 = np.nanpercentile(serie, 75)
        iqr = q3 - q1
        if iqr == 0:
            return np.zeros_like(serie)
        return (serie - mediana) / iqr
    
    else:
        raise ValueError(f"Método de normalização desconhecido: {metodo}")


def preencher_dados_faltantes(dataframe, metodo="interpolacao", limite=5):
    """
    Preenche dados faltantes em um DataFrame.
    
    Parâmetros:
        dataframe: DataFrame com possíveis NaN
        metodo: 'interpolacao', 'media_movel', 'forward_fill'
        limite: número máximo de NaN consecutivos para preencher
    """
    df = dataframe.copy()
    
    if metodo == "interpolacao":
        df = df.interpolate(method="time", limit=limite)
    elif metodo == "media_movel":
        for coluna in df.select_dtypes(include=[np.number]).columns:
            media_movel = df[coluna].rolling(window=7, min_periods=1).mean()
            df[coluna] = df[coluna].fillna(media_movel)
    elif metodo == "forward_fill":
        df = df.fillna(method="ffill", limit=limite)
    
    return df


def criar_janelas_temporais(dados, tamanho_janela, horizonte=1):
    """
    Cria janelas temporais para modelos de séries temporais.
    
    Parâmetros:
        dados: array numpy com os dados
        tamanho_janela: número de passos de tempo para entrada
        horizonte: número de passos à frente para prever
    
    Retorna:
        X: array de features com shape (n_amostras, tamanho_janela, n_features)
        y: array de targets
    """
    dados = np.array(dados)
    if dados.ndim == 1:
        dados = dados.reshape(-1, 1)
    
    n_amostras = len(dados) - tamanho_janela - horizonte + 1
    n_features = dados.shape[1]
    
    X = np.zeros((n_amostras, tamanho_janela, n_features))
    y = np.zeros((n_amostras, horizonte))
    
    for i in range(n_amostras):
        X[i] = dados[i:i + tamanho_janela]
        y[i] = dados[i + tamanho_janela:i + tamanho_janela + horizonte, 0]
    
    return X, y


def calcular_hash_dados(dados):
    """Calcula hash MD5 dos dados para verificação de integridade."""
    if isinstance(dados, pd.DataFrame):
        dados_str = dados.to_json()
    elif isinstance(dados, np.ndarray):
        dados_str = dados.tobytes()
    else:
        dados_str = str(dados)
    
    return hashlib.md5(dados_str.encode() if isinstance(dados_str, str) else dados_str).hexdigest()


def salvar_objeto(objeto, caminho_arquivo):
    """Salva um objeto Python usando pickle."""
    with open(caminho_arquivo, "wb") as f:
        pickle.dump(objeto, f)


def carregar_objeto(caminho_arquivo):
    """Carrega um objeto Python salvo com pickle."""
    with open(caminho_arquivo, "rb") as f:
        return pickle.load(f)


def formatar_numero_brasileiro(numero, casas_decimais=2):
    """Formata um número no padrão brasileiro (vírgula decimal)."""
    formatado = f"{numero:,.{casas_decimais}f}"
    formatado = formatado.replace(",", "X").replace(".", ",").replace("X", ".")
    return formatado


def obter_estacao_ano(data):
    """Retorna a estação do ano para uma data no hemisfério sul."""
    mes = data.month if isinstance(data, datetime) else data
    if mes in [12, 1, 2]:
        return "verao"
    elif mes in [3, 4, 5]:
        return "outono"
    elif mes in [6, 7, 8]:
        return "inverno"
    else:
        return "primavera"


def gerar_datas_futuras(data_inicio, dias):
    """Gera lista de datas futuras a partir de uma data."""
    if isinstance(data_inicio, str):
        data_inicio = pd.Timestamp(data_inicio)
    return pd.date_range(start=data_inicio, periods=dias, freq="D")


def calcular_indice_aridez(precipitacao_mm, evapotranspiracao_mm):
    """
    Calcula o índice de aridez (P/ETP).
    Valores < 0.2: Hiper-árido, 0.2-0.5: Árido, 0.5-0.65: Semi-árido
    """
    if evapotranspiracao_mm == 0:
        return float("inf")
    return precipitacao_mm / evapotranspiracao_mm


def detectar_outliers_iqr(dados, fator=1.5):
    """
    Detecta outliers usando o método IQR (Interquartile Range).
    
    Retorna:
        máscara booleana onde True indica outlier
    """
    dados = np.array(dados, dtype=float)
    q1 = np.nanpercentile(dados, 25)
    q3 = np.nanpercentile(dados, 75)
    iqr = q3 - q1
    limite_inferior = q1 - fator * iqr
    limite_superior = q3 + fator * iqr
    return (dados < limite_inferior) | (dados > limite_superior)


def suavizar_serie(serie, janela=7, metodo="media"):
    """Suaviza uma série temporal com média ou mediana móvel."""
    serie = pd.Series(serie)
    if metodo == "media":
        return serie.rolling(window=janela, center=True, min_periods=1).mean()
    elif metodo == "mediana":
        return serie.rolling(window=janela, center=True, min_periods=1).median()
    else:
        raise ValueError(f"Método desconhecido: {metodo}")
