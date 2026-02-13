# -*- coding: utf-8 -*-
"""
Módulo 01 - Configuração Global do Sistema Meteorológico
Autor: Luiz Tiago Wilcke
Descrição: Parâmetros, constantes físicas, caminhos e configurações do modelo
"""

import os
from datetime import datetime, timedelta

# ============================================================================
# CAMINHOS DO SISTEMA
# ============================================================================
DIRETORIO_BASE = os.path.dirname(os.path.abspath(__file__))
DIRETORIO_DADOS = os.path.join(DIRETORIO_BASE, "dados")
DIRETORIO_GRAFICOS = os.path.join(DIRETORIO_BASE, "graficos")
DIRETORIO_MODELOS = os.path.join(DIRETORIO_BASE, "modelos_salvos")
DIRETORIO_RELATORIOS = os.path.join(DIRETORIO_BASE, "relatorios")
DIRETORIO_RESULTADOS = os.path.join(DIRETORIO_BASE, "resultados")
DIRETORIO_CACHE = os.path.join(DIRETORIO_BASE, "cache")
ARQUIVO_BANCO_DADOS = os.path.join(DIRETORIO_BASE, "meteorologia_parana.db")
ARQUIVO_LOG = os.path.join(DIRETORIO_BASE, "sistema.log")

# Criar diretórios se não existirem
for diretorio in [DIRETORIO_DADOS, DIRETORIO_GRAFICOS, DIRETORIO_MODELOS,
                  DIRETORIO_RELATORIOS, DIRETORIO_RESULTADOS, DIRETORIO_CACHE]:
    os.makedirs(diretorio, exist_ok=True)

# ============================================================================
# CONSTANTES FÍSICAS ATMOSFÉRICAS
# ============================================================================
CONSTANTES_FISICAS = {
    "gravidade": 9.80665,                    # m/s² - aceleração gravitacional
    "constante_gas_seco": 287.058,           # J/(kg·K) - constante do gás para ar seco
    "constante_gas_vapor": 461.5,            # J/(kg·K) - constante do gás para vapor d'água
    "calor_especifico_pressao": 1004.0,      # J/(kg·K) - cp do ar seco
    "calor_especifico_volume": 717.0,        # J/(kg·K) - cv do ar seco
    "calor_latente_vaporizacao": 2.501e6,    # J/kg - calor latente de vaporização
    "calor_latente_fusao": 3.34e5,           # J/kg - calor latente de fusão
    "constante_stefan_boltzmann": 5.67e-8,   # W/(m²·K⁴) - constante de Stefan-Boltzmann
    "constante_von_karman": 0.4,             # adimensional - constante de von Kármán
    "velocidade_angular_terra": 7.2921e-5,   # rad/s - velocidade angular da Terra
    "raio_terra": 6.371e6,                   # m - raio médio da Terra
    "pressao_referencia": 101325.0,          # Pa - pressão de referência ao nível do mar
    "temperatura_referencia": 288.15,        # K - temperatura de referência (15°C)
    "densidade_ar_nivel_mar": 1.225,         # kg/m³ - densidade do ar ao nível do mar
    "viscosidade_cinematica_ar": 1.5e-5,     # m²/s - viscosidade cinemática do ar
    "difusividade_termica_ar": 2.2e-5,       # m²/s - difusividade térmica do ar
    "razao_mistura_saturacao_ref": 0.622,    # adimensional - razão de mistura na saturação
}

# ============================================================================
# PARÂMETROS DO MODELO NUMÉRICO
# ============================================================================
PARAMETROS_MODELO = {
    # Grade computacional
    "resolucao_x_km": 10.0,                 # km - resolução horizontal em x
    "resolucao_y_km": 10.0,                 # km - resolução horizontal em y
    "niveis_verticais": 20,                  # número de níveis verticais
    "altura_topo_modelo": 20000.0,           # m - altura do topo do modelo
    "passo_tempo_segundos": 300,             # s - passo de tempo (5 minutos)
    "pontos_grade_x": 30,                    # pontos de grade em x
    "pontos_grade_y": 25,                    # pontos de grade em y

    # Domínio do Paraná
    "latitude_min": -26.72,                  # graus - limite sul do Paraná
    "latitude_max": -22.52,                  # graus - limite norte do Paraná
    "longitude_min": -54.62,                 # graus - limite oeste do Paraná
    "longitude_max": -48.02,                 # graus - limite leste do Paraná

    # Parâmetros de turbulência
    "coeficiente_difusao_horizontal": 1000.0,  # m²/s
    "comprimento_mistura": 100.0,              # m
    "constante_smagorinsky": 0.2,              # adimensional

    # Parâmetros de microfísica de nuvens
    "raio_critico_goticula": 14e-6,            # m - raio crítico para autoconversão
    "concentracao_nuvem_CCN": 100e6,           # /m³ - concentração de núcleos de condensação
    "eficiencia_coleta": 0.55,                 # adimensional

    # Parâmetros de radiação
    "albedo_superficie": 0.2,                  # adimensional
    "emissividade_superficie": 0.95,           # adimensional
}

# ============================================================================
# PARÂMETROS ESTATÍSTICOS
# ============================================================================
PARAMETROS_ESTATISTICOS = {
    "nivel_confianca": 0.95,
    "numero_amostras_mcmc": 10000,
    "burn_in_mcmc": 2000,
    "numero_cadeias_mcmc": 4,
    "semente_aleatoria": 42,
    "tamanho_janela_movel": 30,              # dias
    "ordem_maxima_arima_p": 5,
    "ordem_maxima_arima_d": 2,
    "ordem_maxima_arima_q": 5,
    "periodo_sazonalidade": 365,             # dias
    "limiar_outlier_iqr": 1.5,
    "numero_folds_cv": 5,
    "percentual_teste": 0.2,
    "percentual_validacao": 0.15,
}

# ============================================================================
# PARÂMETROS DE MACHINE LEARNING
# ============================================================================
PARAMETROS_ML = {
    "numero_arvores_rf": 500,
    "profundidade_maxima_rf": 15,
    "taxa_aprendizado_gb": 0.01,
    "numero_estimadores_gb": 1000,
    "neuronios_camada_oculta": [256, 128, 64, 32],
    "taxa_aprendizado_nn": 0.001,
    "epocas_treinamento": 200,
    "tamanho_lote": 64,
    "dropout_taxa": 0.3,
    "unidades_lstm": 128,
    "camadas_lstm": 2,
    "janela_temporal_lstm": 30,              # dias de look-back
    "horizonte_previsao": 15,                # dias de previsão à frente
    "paciencia_early_stopping": 20,
}

# ============================================================================
# CONFIGURAÇÃO DE COLETA DE DADOS
# ============================================================================
CONFIGURACAO_COLETA = {
    "url_base_inmet": "https://apitempo.inmet.gov.br",
    "url_base_nasa_power": "https://power.larc.nasa.gov/api/temporal/daily/point",
    "timeout_requisicao": 30,                # segundos
    "max_tentativas": 3,
    "pausa_entre_requisicoes": 1.0,          # segundos
    "data_inicio_coleta": "2020-01-01",
    "data_fim_coleta": "2025-12-31",
    "parametros_nasa": [
        "PRECTOTCORR",    # Precipitação corrigida
        "T2M",            # Temperatura a 2m
        "T2M_MAX",        # Temperatura máxima a 2m
        "T2M_MIN",        # Temperatura mínima a 2m
        "RH2M",           # Umidade relativa a 2m
        "WS2M",           # Velocidade do vento a 2m
        "WD2M",           # Direção do vento a 2m
        "PS",             # Pressão superficial
        "ALLSKY_SFC_SW_DWN",  # Radiação solar incidente
        "CLRSKY_SFC_SW_DWN",  # Radiação solar céu claro
    ],
}

# ============================================================================
# PARÂMETROS DE VISUALIZAÇÃO
# ============================================================================
PARAMETROS_VISUALIZACAO = {
    "largura_figura": 14,
    "altura_figura": 10,
    "tamanho_figura": [14, 10],
    "tamanho_fonte": 12,
    "dpi": 150,
    "formato_saida": "png",
    "estilo_matplotlib": "seaborn-v0_8-whitegrid",
    "paleta_cores": "YlGnBu",
    "paleta_divergente": "RdYlBu_r",
    "esquema_cores": ["#1E88E5", "#43A047", "#E53935", "#FB8C00", "#8E24AA", "#00ACC1", "#F4511E", "#6D4C41"],
    "tamanho_fonte_titulo": 16,
    "tamanho_fonte_eixo": 12,
    "tamanho_fonte_legenda": 10,
    "transparencia_alpha": 0.7,
    "numero_total_graficos": 20,
}

# ============================================================================
# PARÂMETROS DO FILTRO DE KALMAN
# ============================================================================
PARAMETROS_KALMAN = {
    "tamanho_ensemble": 50,
    "fator_inflacao": 1.05,
    "raio_localizacao_km": 100.0,
    "variancia_observacao": 1.0,
    "variancia_modelo": 2.0,
    "covariancia_inicial": 10.0,
    "ruido_processo": 0.1,
    "ruido_observacao": 1.0,
}

# ============================================================================
# LISTA DE MESORREGIÕES DO PARANÁ
# ============================================================================
MESORREGIOES_PARANA = [
    "Noroeste Paranaense",
    "Centro Ocidental Paranaense",
    "Norte Central Paranaense",
    "Norte Pioneiro Paranaense",
    "Centro Oriental Paranaense",
    "Oeste Paranaense",
    "Sudoeste Paranaense",
    "Centro-Sul Paranaense",
    "Sudeste Paranaense",
    "Metropolitana de Curitiba",
]

# ============================================================================
# ESTAÇÕES DO ANO
# ============================================================================
ESTACOES_ANO = {
    "verao": {"meses": [12, 1, 2], "nome": "Verão"},
    "outono": {"meses": [3, 4, 5], "nome": "Outono"},
    "inverno": {"meses": [6, 7, 8], "nome": "Inverno"},
    "primavera": {"meses": [9, 10, 11], "nome": "Primavera"},
}

def obter_parametro_coriolis(latitude_graus):
    """Calcula o parâmetro de Coriolis para uma dada latitude."""
    import math
    return 2.0 * CONSTANTES_FISICAS["velocidade_angular_terra"] * math.sin(
        math.radians(latitude_graus)
    )

def obter_configuracao_completa():
    """Retorna todas as configurações consolidadas em um dicionário."""
    return {
        "constantes_fisicas": CONSTANTES_FISICAS,
        "parametros_modelo": PARAMETROS_MODELO,
        "parametros_estatisticos": PARAMETROS_ESTATISTICOS,
        "parametros_ml": PARAMETROS_ML,
        "configuracao_coleta": CONFIGURACAO_COLETA,
        "parametros_visualizacao": PARAMETROS_VISUALIZACAO,
        "parametros_kalman": PARAMETROS_KALMAN,
    }
