# -*- coding: utf-8 -*-
"""
Módulo 44 - Modelo Numérico Integrado
Autor: Luiz Tiago Wilcke
Descrição: Integra todas as equações diferenciais atmosféricas em um modelo coerente
"""

import numpy as np
from equacoes_navier_stokes import EquacoesNavierStokesAtmosfericas
from equacao_continuidade import EquacaoContinuidade
from termodinamica_atmosferica import TermodinamicaAtmosferica
from dinamica_umidade import DinamicaUmidade
from modelo_conveccao import ModeloConveccao
from camada_limite import CamadaLimite
from radiacao_solar import RadiacaoSolar
from solver_numerico import SolverNumerico
from configuracao import PARAMETROS_MODELO
from logger_sistema import configurar_logger

logger = configurar_logger("ModeloNumericoIntegrado")


class ModeloNumericoIntegrado:
    """Modelo numérico que integra todas as equações diferenciais."""

    def __init__(self, latitude_central=-25.0):
        self.navier_stokes = EquacoesNavierStokesAtmosfericas(latitude_central)
        self.continuidade = EquacaoContinuidade()
        self.termodinamica = TermodinamicaAtmosferica()
        self.umidade = DinamicaUmidade()
        self.conveccao = ModeloConveccao()
        self.camada_limite = CamadaLimite()
        self.radiacao = RadiacaoSolar()
        self.solver = SolverNumerico()
        
        self.dt = PARAMETROS_MODELO["passo_tempo_segundos"]
        self.nx = PARAMETROS_MODELO["pontos_grade_x"]
        self.ny = PARAMETROS_MODELO["pontos_grade_y"]

    def inicializar_campos(self, T_media=20.0, p_media=1013.25, q_media=0.012):
        """Inicializa os campos meteorológicos."""
        ny, nx = self.ny, self.nx
        
        # Temperatura (gradiente latitudinal)
        lat_range = np.linspace(-22, -27, ny)
        T = T_media + (lat_range[:, np.newaxis] + 25) * 1.5 + np.random.normal(0, 0.5, (ny, nx))
        
        # Pressão (variação natural)
        p = p_media + np.random.normal(0, 2, (ny, nx))
        
        # Umidade (mais úmida perto da costa)
        lon_range = np.linspace(-49, -55, nx)
        q = q_media * (1 + 0.2 * (lon_range[np.newaxis, :] + 52) / 3)
        q += np.random.normal(0, 0.001, (ny, nx))
        q = np.clip(q, 0.001, 0.025)
        
        # Densidade do ar
        rho = p * 100 / (287.058 * (T + 273.15))
        
        # Vento geostrófico
        u, v = self.navier_stokes.resolver_vento_geostrofico(p, rho)
        
        campos = {
            "temperatura": T, "pressao": p, "umidade": q,
            "densidade": rho, "vento_u": u, "vento_v": v,
        }
        
        logger.info(f"Campos inicializados: {ny}x{nx}, T={T.mean():.1f}°C, p={p.mean():.1f}hPa")
        return campos

    def passo_temporal(self, campos, dia_ano=180):
        """Executa um passo temporal completo do modelo."""
        T = campos["temperatura"]
        p = campos["pressao"]
        q = campos["umidade"]
        rho = campos["densidade"]
        u = campos["vento_u"]
        v = campos["vento_v"]
        
        # 1. Dinâmica (Navier-Stokes)
        u_novo, v_novo = self.navier_stokes.passo_temporal_runge_kutta_2(
            u, v, p, T, rho, self.dt
        )
        
        # 2. Radiação solar
        Rn = self.radiacao.calcular_radiacao_liquida(
            self.radiacao.calcular_radiacao_topo_atmosfera(dia_ano, -25.0),
            T, T - 2, 70, 0.4
        )
        
        # 3. Evapotranspiração
        ET = self.umidade.calcular_evaporacao_penman_monteith(
            Rn / 1e6, T, np.sqrt(u**2 + v**2), 70 * np.ones_like(T)
        )
        fonte_evaporacao = ET / (86400 * 1000)  # mm/dia → kg/kg/s (aprox.)
        
        # 4. Condensação
        q_sat = self.termodinamica.razao_mistura_saturacao(T, p) / 1000  # g/kg → kg/kg
        condensacao = self.umidade.calcular_condensacao(q, q_sat)
        
        # 5. Transporte de umidade
        q_novo = self.umidade.resolver_adveccao_difusao_2d(
            q, u_novo, v_novo, fonte_evaporacao, condensacao, self.dt
        )
        
        # 6. Aquecimento/resfriamento
        dT_radiacao = Rn / (rho * 1004 * 1000) * self.dt  # Aquecimento radiativo (simplificado)
        dT_condensacao = condensacao * 2.5e6 / 1004  # Liberação de calor latente
        T_novo = T + dT_radiacao + dT_condensacao * self.dt
        
        # Atualizar campos
        campos_novos = {
            "temperatura": T_novo, "pressao": p,
            "umidade": q_novo, "densidade": rho,
            "vento_u": u_novo, "vento_v": v_novo,
            "condensacao": condensacao, "evapotranspiracao": ET,
        }
        
        return campos_novos

    def simular(self, n_passos, campos_iniciais=None, dia_ano_inicio=1):
        """Executa a simulação completa."""
        if campos_iniciais is None:
            campos_iniciais = self.inicializar_campos()
        
        campos = campos_iniciais
        historico = {"precipitacao": [], "temperatura_media": [], "umidade_media": []}
        
        logger.info(f"Iniciando simulação: {n_passos} passos")
        
        for passo in range(n_passos):
            dia = dia_ano_inicio + (passo * self.dt) / 86400
            dia_ano = int(dia) % 365
            
            campos = self.passo_temporal(campos, dia_ano)
            
            # Estimar precipitação
            precip = np.maximum(campos.get("condensacao", np.zeros((self.ny, self.nx))), 0)
            precip_mm = precip * campos["densidade"] * 1000 * self.dt  # kg/m²/s → mm
            
            historico["precipitacao"].append(precip_mm.mean())
            historico["temperatura_media"].append(campos["temperatura"].mean())
            historico["umidade_media"].append(campos["umidade"].mean())
            
            if passo % 100 == 0:
                logger.info(f"Passo {passo}/{n_passos}: T={campos['temperatura'].mean():.1f}°C, "
                           f"q={campos['umidade'].mean()*1000:.1f}g/kg")
        
        logger.info("Simulação concluída")
        return campos, historico
