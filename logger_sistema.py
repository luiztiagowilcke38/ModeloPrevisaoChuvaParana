# -*- coding: utf-8 -*-
"""
Módulo 03 - Sistema de Logging Centralizado
Autor: Luiz Tiago Wilcke
Descrição: Configuração e gerenciamento de logs do sistema meteorológico
"""

import logging
import os
import sys
from datetime import datetime
from configuracao import ARQUIVO_LOG


def configurar_logger(nome_modulo, nivel=logging.INFO):
    """
    Configura e retorna um logger para o módulo especificado.
    
    Parâmetros:
        nome_modulo: Nome do módulo para identificação no log
        nivel: Nível mínimo de logging (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    
    Retorna:
        Logger configurado
    """
    logger = logging.getLogger(nome_modulo)
    
    if logger.handlers:
        return logger
    
    logger.setLevel(nivel)
    
    # Formato detalhado para arquivo
    formato_arquivo = logging.Formatter(
        fmt="%(asctime)s | %(name)-30s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Formato simplificado para console
    formato_console = logging.Formatter(
        fmt="[%(levelname)s] %(name)s: %(message)s"
    )
    
    # Handler para arquivo
    handler_arquivo = logging.FileHandler(ARQUIVO_LOG, encoding="utf-8")
    handler_arquivo.setLevel(logging.DEBUG)
    handler_arquivo.setFormatter(formato_arquivo)
    
    # Handler para console
    handler_console = logging.StreamHandler(sys.stdout)
    handler_console.setLevel(nivel)
    handler_console.setFormatter(formato_console)
    
    logger.addHandler(handler_arquivo)
    logger.addHandler(handler_console)
    
    return logger


def registrar_inicio_modulo(logger, nome_modulo):
    """Registra o início da execução de um módulo."""
    logger.info(f"{'='*60}")
    logger.info(f"Iniciando módulo: {nome_modulo}")
    logger.info(f"Horário: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"{'='*60}")


def registrar_fim_modulo(logger, nome_modulo, tempo_execucao=None):
    """Registra o fim da execução de um módulo."""
    msg = f"Módulo {nome_modulo} finalizado"
    if tempo_execucao is not None:
        msg += f" em {tempo_execucao:.2f} segundos"
    logger.info(msg)
    logger.info(f"{'='*60}")


def registrar_progresso(logger, etapa_atual, total_etapas, descricao=""):
    """Registra o progresso de uma tarefa."""
    percentual = (etapa_atual / total_etapas) * 100
    barra = "█" * int(percentual / 5) + "░" * (20 - int(percentual / 5))
    logger.info(f"Progresso: [{barra}] {percentual:.1f}% - {descricao}")


def registrar_erro_detalhado(logger, erro, contexto=""):
    """Registra um erro com informações detalhadas."""
    logger.error(f"ERRO em {contexto}: {type(erro).__name__}: {str(erro)}")
    import traceback
    logger.debug(f"Traceback completo:\n{traceback.format_exc()}")
