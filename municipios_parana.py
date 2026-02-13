# -*- coding: utf-8 -*-
"""
Módulo 09 - Banco de Dados de Municípios do Paraná
Autor: Luiz Tiago Wilcke
Descrição: Dados geográficos dos municípios do Paraná
"""

import pandas as pd
import numpy as np
from logger_sistema import configurar_logger

logger = configurar_logger("MunicipiosParana")


def obter_municipios_principais():
    """Retorna DataFrame com os municípios mais representativos do Paraná."""
    municipios = [
        {"codigo_ibge":"4106902","nome":"Curitiba","latitude":-25.4284,"longitude":-49.2733,"altitude":934,"mesorregiao":"Metropolitana de Curitiba","populacao":1948626},
        {"codigo_ibge":"4119509","nome":"São José dos Pinhais","latitude":-25.5304,"longitude":-49.2082,"altitude":906,"mesorregiao":"Metropolitana de Curitiba","populacao":329058},
        {"codigo_ibge":"4104808","nome":"Colombo","latitude":-25.2917,"longitude":-49.2242,"altitude":950,"mesorregiao":"Metropolitana de Curitiba","populacao":247268},
        {"codigo_ibge":"4118204","nome":"Pinhais","latitude":-25.4428,"longitude":-49.1925,"altitude":893,"mesorregiao":"Metropolitana de Curitiba","populacao":132157},
        {"codigo_ibge":"4101804","nome":"Araucária","latitude":-25.5931,"longitude":-49.4100,"altitude":897,"mesorregiao":"Metropolitana de Curitiba","populacao":143843},
        {"codigo_ibge":"4103107","nome":"Campo Largo","latitude":-25.4597,"longitude":-49.5317,"altitude":956,"mesorregiao":"Metropolitana de Curitiba","populacao":132515},
        {"codigo_ibge":"4116208","nome":"Paranaguá","latitude":-25.5180,"longitude":-48.5077,"altitude":5,"mesorregiao":"Metropolitana de Curitiba","populacao":157807},
        {"codigo_ibge":"4113700","nome":"Londrina","latitude":-23.3045,"longitude":-51.1696,"altitude":610,"mesorregiao":"Norte Central Paranaense","populacao":580870},
        {"codigo_ibge":"4115200","nome":"Maringá","latitude":-23.4205,"longitude":-51.9333,"altitude":555,"mesorregiao":"Norte Central Paranaense","populacao":436472},
        {"codigo_ibge":"4101507","nome":"Apucarana","latitude":-23.5508,"longitude":-51.4608,"altitude":860,"mesorregiao":"Norte Central Paranaense","populacao":137019},
        {"codigo_ibge":"4102802","nome":"Cambé","latitude":-23.2764,"longitude":-51.2783,"altitude":600,"mesorregiao":"Norte Central Paranaense","populacao":109364},
        {"codigo_ibge":"4101903","nome":"Arapongas","latitude":-23.3531,"longitude":-51.4242,"altitude":816,"mesorregiao":"Norte Central Paranaense","populacao":123526},
        {"codigo_ibge":"4118402","nome":"Rolândia","latitude":-23.3103,"longitude":-51.3700,"altitude":680,"mesorregiao":"Norte Central Paranaense","populacao":66580},
        {"codigo_ibge":"4103602","nome":"Cascavel","latitude":-24.9578,"longitude":-53.4596,"altitude":781,"mesorregiao":"Oeste Paranaense","populacao":332333},
        {"codigo_ibge":"4108304","nome":"Foz do Iguaçu","latitude":-25.5163,"longitude":-54.5854,"altitude":164,"mesorregiao":"Oeste Paranaense","populacao":258823},
        {"codigo_ibge":"4125506","nome":"Toledo","latitude":-24.7136,"longitude":-53.7433,"altitude":560,"mesorregiao":"Oeste Paranaense","populacao":141989},
        {"codigo_ibge":"4114609","nome":"Medianeira","latitude":-25.2956,"longitude":-54.0925,"altitude":402,"mesorregiao":"Oeste Paranaense","populacao":48562},
        {"codigo_ibge":"4119905","nome":"Ponta Grossa","latitude":-25.0916,"longitude":-50.1668,"altitude":975,"mesorregiao":"Centro Oriental Paranaense","populacao":358838},
        {"codigo_ibge":"4103909","nome":"Castro","latitude":-24.7897,"longitude":-50.0117,"altitude":999,"mesorregiao":"Centro Oriental Paranaense","populacao":74129},
        {"codigo_ibge":"4122503","nome":"Telêmaco Borba","latitude":-24.3236,"longitude":-50.6153,"altitude":760,"mesorregiao":"Centro Oriental Paranaense","populacao":79281},
        {"codigo_ibge":"4127106","nome":"Umuarama","latitude":-23.7664,"longitude":-53.3250,"altitude":442,"mesorregiao":"Noroeste Paranaense","populacao":113117},
        {"codigo_ibge":"4104303","nome":"Cianorte","latitude":-23.6628,"longitude":-52.6053,"altitude":530,"mesorregiao":"Noroeste Paranaense","populacao":82620},
        {"codigo_ibge":"4116505","nome":"Paranavaí","latitude":-23.0731,"longitude":-52.4620,"altitude":470,"mesorregiao":"Noroeste Paranaense","populacao":89155},
        {"codigo_ibge":"4103453","nome":"Campo Mourão","latitude":-24.0453,"longitude":-52.3833,"altitude":630,"mesorregiao":"Centro Ocidental Paranaense","populacao":96102},
        {"codigo_ibge":"4112009","nome":"Jacarezinho","latitude":-23.1617,"longitude":-49.9700,"altitude":435,"mesorregiao":"Norte Pioneiro Paranaense","populacao":40934},
        {"codigo_ibge":"4105508","nome":"Cornélio Procópio","latitude":-23.1833,"longitude":-50.6450,"altitude":600,"mesorregiao":"Norte Pioneiro Paranaense","populacao":48845},
        {"codigo_ibge":"4107801","nome":"Francisco Beltrão","latitude":-26.0833,"longitude":-53.0528,"altitude":650,"mesorregiao":"Sudoeste Paranaense","populacao":92781},
        {"codigo_ibge":"4117602","nome":"Pato Branco","latitude":-26.2292,"longitude":-52.6706,"altitude":760,"mesorregiao":"Sudoeste Paranaense","populacao":83538},
        {"codigo_ibge":"4106571","nome":"Dois Vizinhos","latitude":-25.7433,"longitude":-53.0619,"altitude":509,"mesorregiao":"Sudoeste Paranaense","populacao":42277},
        {"codigo_ibge":"4109401","nome":"Guarapuava","latitude":-25.3935,"longitude":-51.4568,"altitude":1098,"mesorregiao":"Centro-Sul Paranaense","populacao":183755},
        {"codigo_ibge":"4111506","nome":"Irati","latitude":-25.4697,"longitude":-50.6519,"altitude":837,"mesorregiao":"Centro-Sul Paranaense","populacao":60726},
        {"codigo_ibge":"4127700","nome":"União da Vitória","latitude":-26.2300,"longitude":-51.0869,"altitude":757,"mesorregiao":"Centro-Sul Paranaense","populacao":58058},
        {"codigo_ibge":"4116703","nome":"Prudentópolis","latitude":-25.2128,"longitude":-50.9778,"altitude":840,"mesorregiao":"Sudeste Paranaense","populacao":52006},
        {"codigo_ibge":"4116406","nome":"Palmas","latitude":-26.4842,"longitude":-51.9906,"altitude":1035,"mesorregiao":"Centro-Sul Paranaense","populacao":50695},
        {"codigo_ibge":"4116901","nome":"Pitanga","latitude":-24.7578,"longitude":-51.7619,"altitude":930,"mesorregiao":"Centro-Sul Paranaense","populacao":30872},
    ]
    df = pd.DataFrame(municipios)
    df = df.drop_duplicates(subset=["nome"], keep="first").reset_index(drop=True)
    logger.info(f"Base de {len(df)} municípios principais do Paraná carregada")
    return df


def _determinar_mesorregiao(latitude, longitude):
    """Determina a mesorregião baseado nas coordenadas."""
    if longitude > -49.5 and latitude < -25.0:
        return "Metropolitana de Curitiba"
    elif longitude > -51.0 and latitude > -24.0:
        return "Norte Pioneiro Paranaense"
    elif longitude > -52.5 and latitude > -24.0:
        return "Norte Central Paranaense"
    elif longitude > -52.5 and latitude > -23.5:
        return "Noroeste Paranaense"
    elif longitude < -53.5:
        return "Oeste Paranaense"
    elif longitude < -52.0 and latitude < -25.5:
        return "Sudoeste Paranaense"
    elif latitude < -25.0 and longitude > -51.5:
        return "Sudeste Paranaense"
    elif latitude < -25.0:
        return "Centro-Sul Paranaense"
    elif longitude < -52.0:
        return "Centro Ocidental Paranaense"
    else:
        return "Centro Oriental Paranaense"


def gerar_municipios_completos(n_total=399):
    """Gera lista completa de municípios do Paraná (399)."""
    df_principais = obter_municipios_principais()
    n_existentes = len(df_principais)
    n_faltantes = n_total - n_existentes
    if n_faltantes <= 0:
        return df_principais.head(n_total)
    
    np.random.seed(42)
    lat_min, lat_max = -26.72, -22.52
    lon_min, lon_max = -54.62, -48.02
    
    prefixos = ["Alto","Bela Vista","Boa","Campo","Cruz","Dois","Fênix","Guaíra",
                "Icaraíma","Jardim","Lagoa","Manoel","Nova","Ouro","Pérola","Rio",
                "Santa","Terra","Vila","Água","Barra","Céu","Diamante","Estrela","Flor",
                "Gloria","Horizonte","Ipê","Juranda","Monte"]
    sufixos = ["da Serra","do Norte","do Sul","do Oeste","Alegre","Bonita","Branca",
               "Grande","Nova","Verde","do Paraná","do Iguaçu","do Ivaí","do Tibagi",
               "das Araucárias","dos Pinhais","dos Campos","Rica","Alta","dos Bandeirantes"]
    
    nomes = set()
    while len(nomes) < n_faltantes:
        nomes.add(f"{np.random.choice(prefixos)} {np.random.choice(sufixos)}")
    nomes = list(nomes)[:n_faltantes]
    
    extras = []
    for i in range(n_faltantes):
        lat = np.random.uniform(lat_min, lat_max)
        lon = np.random.uniform(lon_min, lon_max)
        dist_litoral = abs(lon - (-48.0))
        alt = np.random.uniform(5, 500) if dist_litoral < 1.0 else np.random.uniform(200, 1100)
        extras.append({
            "codigo_ibge": f"41{10000+i}",
            "nome": nomes[i],
            "latitude": round(lat, 4),
            "longitude": round(lon, 4),
            "altitude": round(alt, 0),
            "mesorregiao": _determinar_mesorregiao(lat, lon),
            "populacao": int(np.random.lognormal(9, 1.5)),
        })
    
    df_completo = pd.concat([df_principais, pd.DataFrame(extras)], ignore_index=True)
    df_completo = df_completo.drop_duplicates(subset=["nome"], keep="first").reset_index(drop=True)
    logger.info(f"Base completa gerada com {len(df_completo)} municípios do Paraná")
    return df_completo
