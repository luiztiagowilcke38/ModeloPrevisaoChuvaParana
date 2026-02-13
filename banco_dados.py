# -*- coding: utf-8 -*-
"""
Módulo 05 - Gerenciamento de Banco de Dados
Autor: Luiz Tiago Wilcke
Descrição: Armazenamento e recuperação de dados meteorológicos com SQLite
"""

import sqlite3
import pandas as pd
import numpy as np
import json
from datetime import datetime

from configuracao import ARQUIVO_BANCO_DADOS
from logger_sistema import configurar_logger
from excecoes import ErroBancoDados

logger = configurar_logger("BancoDados")


class GerenciadorBancoDados:
    """Gerencia todas as operações de banco de dados do sistema."""

    def __init__(self, caminho_banco=None):
        self.caminho_banco = caminho_banco or ARQUIVO_BANCO_DADOS
        self._criar_tabelas()

    def _conectar(self):
        """Cria conexão com o banco de dados."""
        try:
            conexao = sqlite3.connect(self.caminho_banco)
            conexao.execute("PRAGMA journal_mode=WAL")
            conexao.execute("PRAGMA foreign_keys=ON")
            return conexao
        except sqlite3.Error as e:
            raise ErroBancoDados(f"Erro ao conectar ao banco: {e}")

    def _criar_tabelas(self):
        """Cria as tabelas do sistema se não existirem."""
        conexao = self._conectar()
        cursor = conexao.cursor()

        # Tabela de municípios
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS municipios (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                codigo_ibge TEXT UNIQUE NOT NULL,
                nome TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                altitude REAL,
                mesorregiao TEXT,
                populacao INTEGER
            )
        """)

        # Tabela de dados meteorológicos
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS dados_meteorologicos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                municipio_id INTEGER,
                data_hora TIMESTAMP NOT NULL,
                temperatura_celsius REAL,
                umidade_relativa REAL,
                pressao_hpa REAL,
                velocidade_vento REAL,
                direcao_vento REAL,
                precipitacao_mm REAL,
                radiacao_solar REAL,
                ponto_orvalho REAL,
                fonte TEXT,
                FOREIGN KEY (municipio_id) REFERENCES municipios(id)
            )
        """)

        # Tabela de previsões
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS previsoes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                municipio_id INTEGER,
                data_previsao DATE NOT NULL,
                data_geracao TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                modelo TEXT NOT NULL,
                precipitacao_prevista REAL,
                intervalo_inferior REAL,
                intervalo_superior REAL,
                probabilidade_chuva REAL,
                confianca REAL,
                FOREIGN KEY (municipio_id) REFERENCES municipios(id)
            )
        """)

        # Tabela de resultados de modelos
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS resultados_modelos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nome_modelo TEXT NOT NULL,
                data_execucao TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metricas_json TEXT,
                parametros_json TEXT,
                descricao TEXT
            )
        """)

        # Índices para performance
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_dados_data 
            ON dados_meteorologicos(data_hora)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_dados_municipio 
            ON dados_meteorologicos(municipio_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_previsoes_data 
            ON previsoes(data_previsao)
        """)

        conexao.commit()
        conexao.close()
        logger.info("Tabelas do banco de dados criadas/verificadas com sucesso")

    def inserir_municipios(self, dataframe_municipios):
        """Insere ou atualiza dados de municípios."""
        conexao = self._conectar()
        contagem = 0
        for _, row in dataframe_municipios.iterrows():
            try:
                conexao.execute("""
                    INSERT OR REPLACE INTO municipios 
                    (codigo_ibge, nome, latitude, longitude, altitude, mesorregiao, populacao)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    str(row.get("codigo_ibge", "")),
                    row.get("nome", ""),
                    row.get("latitude", 0),
                    row.get("longitude", 0),
                    row.get("altitude", None),
                    row.get("mesorregiao", ""),
                    row.get("populacao", None),
                ))
                contagem += 1
            except sqlite3.Error as e:
                logger.warning(f"Erro ao inserir município {row.get('nome', '?')}: {e}")

        conexao.commit()
        conexao.close()
        logger.info(f"{contagem} municípios inseridos/atualizados")

    def inserir_dados_meteorologicos(self, dataframe_dados, municipio_id, fonte="INMET"):
        """Insere dados meteorológicos para um município."""
        conexao = self._conectar()
        contagem = 0

        for _, row in dataframe_dados.iterrows():
            try:
                conexao.execute("""
                    INSERT INTO dados_meteorologicos 
                    (municipio_id, data_hora, temperatura_celsius, umidade_relativa,
                     pressao_hpa, velocidade_vento, direcao_vento, precipitacao_mm,
                     radiacao_solar, ponto_orvalho, fonte)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    municipio_id,
                    str(row.get("data_hora", "")),
                    row.get("temperatura_celsius", None),
                    row.get("umidade_relativa", None),
                    row.get("pressao_hpa", None),
                    row.get("velocidade_vento", None),
                    row.get("direcao_vento", None),
                    row.get("precipitacao_mm", None),
                    row.get("radiacao_solar", None),
                    row.get("ponto_orvalho", None),
                    fonte,
                ))
                contagem += 1
            except sqlite3.Error as e:
                logger.debug(f"Erro ao inserir dado: {e}")

        conexao.commit()
        conexao.close()
        logger.info(f"{contagem} registros meteorológicos inseridos para município {municipio_id}")

    def obter_dados_meteorologicos(self, municipio_id=None, data_inicio=None, data_fim=None):
        """Recupera dados meteorológicos com filtros opcionais."""
        conexao = self._conectar()
        query = "SELECT * FROM dados_meteorologicos WHERE 1=1"
        parametros = []

        if municipio_id is not None:
            query += " AND municipio_id = ?"
            parametros.append(municipio_id)
        if data_inicio is not None:
            query += " AND data_hora >= ?"
            parametros.append(str(data_inicio))
        if data_fim is not None:
            query += " AND data_hora <= ?"
            parametros.append(str(data_fim))

        query += " ORDER BY data_hora"
        df = pd.read_sql_query(query, conexao, params=parametros)
        conexao.close()
        return df

    def inserir_previsoes(self, previsoes_lista):
        """Insere previsões no banco de dados."""
        conexao = self._conectar()
        for prev in previsoes_lista:
            try:
                conexao.execute("""
                    INSERT INTO previsoes 
                    (municipio_id, data_previsao, modelo, precipitacao_prevista,
                     intervalo_inferior, intervalo_superior, probabilidade_chuva, confianca)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    prev.get("municipio_id"),
                    str(prev.get("data_previsao")),
                    prev.get("modelo", "ensemble"),
                    prev.get("precipitacao_prevista"),
                    prev.get("intervalo_inferior"),
                    prev.get("intervalo_superior"),
                    prev.get("probabilidade_chuva"),
                    prev.get("confianca"),
                ))
            except sqlite3.Error as e:
                logger.warning(f"Erro ao inserir previsão: {e}")

        conexao.commit()
        conexao.close()

    def inserir_resultado_modelo(self, nome_modelo, metricas, parametros, descricao=""):
        """Salva resultados de um modelo."""
        conexao = self._conectar()
        conexao.execute("""
            INSERT INTO resultados_modelos (nome_modelo, metricas_json, parametros_json, descricao)
            VALUES (?, ?, ?, ?)
        """, (
            nome_modelo,
            json.dumps(metricas, default=str),
            json.dumps(parametros, default=str),
            descricao,
        ))
        conexao.commit()
        conexao.close()

    def obter_municipios(self):
        """Retorna DataFrame com todos os municípios."""
        conexao = self._conectar()
        df = pd.read_sql_query("SELECT * FROM municipios ORDER BY nome", conexao)
        conexao.close()
        return df

    def obter_previsoes(self, municipio_id=None, modelo=None):
        """Retorna previsões com filtros opcionais."""
        conexao = self._conectar()
        query = "SELECT * FROM previsoes WHERE 1=1"
        parametros = []

        if municipio_id is not None:
            query += " AND municipio_id = ?"
            parametros.append(municipio_id)
        if modelo is not None:
            query += " AND modelo = ?"
            parametros.append(modelo)

        query += " ORDER BY data_previsao"
        df = pd.read_sql_query(query, conexao, params=parametros)
        conexao.close()
        return df
