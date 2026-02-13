# -*- coding: utf-8 -*-
"""
Módulo 04 - Exceções Customizadas
Autor: Luiz Tiago Wilcke
Descrição: Hierarquia de exceções específicas do sistema meteorológico
"""


class ErroSistemaMeteorologico(Exception):
    """Exceção base do sistema meteorológico."""
    pass


class ErroColetaDados(ErroSistemaMeteorologico):
    """Erro durante a coleta de dados de APIs externas."""
    pass


class ErroProcessamentoDados(ErroSistemaMeteorologico):
    """Erro durante o processamento de dados."""
    pass


class ErroDadosInsuficientes(ErroSistemaMeteorologico):
    """Dados insuficientes para realizar a operação."""
    pass


class ErroModeloNumerico(ErroSistemaMeteorologico):
    """Erro durante a resolução numérica de equações."""
    pass


class ErroConvergencia(ErroModeloNumerico):
    """Erro de convergência no solver numérico."""
    pass


class ErroEstabilidadeNumerica(ErroModeloNumerico):
    """Instabilidade numérica detectada."""
    pass


class ErroModeloEstatistico(ErroSistemaMeteorologico):
    """Erro em modelos estatísticos."""
    pass


class ErroTreinamentoML(ErroSistemaMeteorologico):
    """Erro durante o treinamento de modelos de ML."""
    pass


class ErroPrevisao(ErroSistemaMeteorologico):
    """Erro durante a geração de previsões."""
    pass


class ErroCalibracao(ErroSistemaMeteorologico):
    """Erro durante a calibração do modelo."""
    pass


class ErroVisualizacao(ErroSistemaMeteorologico):
    """Erro durante a geração de gráficos."""
    pass


class ErroBancoDados(ErroSistemaMeteorologico):
    """Erro de acesso ao banco de dados."""
    pass


class ErroInterpolacao(ErroSistemaMeteorologico):
    """Erro durante interpolação espacial."""
    pass


class ErroValidacao(ErroSistemaMeteorologico):
    """Erro de validação de dados."""
    pass
