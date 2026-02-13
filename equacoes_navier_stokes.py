# -*- coding: utf-8 -*-
"""
Módulo 14 - Equações de Navier-Stokes Atmosféricas
Autor: Luiz Tiago Wilcke
Descrição: Implementação das equações de Navier-Stokes simplificadas
           para dinâmica atmosférica (equações primitivas)
           
As equações primitivas da atmosfera são:

    ∂u/∂t + u·∂u/∂x + v·∂u/∂y - f·v = -1/ρ · ∂p/∂x + ν·∇²u
    ∂v/∂t + u·∂v/∂x + v·∂v/∂y + f·u = -1/ρ · ∂p/∂y + ν·∇²v
    ∂p/∂z = -ρ·g  (aproximação hidrostática)

onde:
    u, v: componentes do vento (m/s)
    f: parâmetro de Coriolis (rad/s)
    ρ: densidade do ar (kg/m³)
    p: pressão (Pa)
    ν: viscosidade cinemática (m²/s)
"""

import numpy as np
from scipy.integrate import solve_ivp

from configuracao import CONSTANTES_FISICAS, PARAMETROS_MODELO
from logger_sistema import configurar_logger

logger = configurar_logger("NavierStokes")


class EquacoesNavierStokesAtmosfericas:
    """Resolve equações de Navier-Stokes simplificadas para a atmosfera."""

    def __init__(self, latitude_central=-25.0):
        self.g = CONSTANTES_FISICAS["gravidade"]
        self.R_d = CONSTANTES_FISICAS["constante_gas_seco"]
        self.c_p = CONSTANTES_FISICAS["calor_especifico_pressao"]
        self.omega = CONSTANTES_FISICAS["velocidade_angular_terra"]
        self.nu = CONSTANTES_FISICAS["viscosidade_cinematica_ar"]
        self.rho_ref = CONSTANTES_FISICAS["densidade_ar_nivel_mar"]
        self.p_ref = CONSTANTES_FISICAS["pressao_referencia"]
        
        # Parâmetro de Coriolis
        self.f = 2 * self.omega * np.sin(np.radians(latitude_central))
        self.beta = 2 * self.omega * np.cos(np.radians(latitude_central)) / CONSTANTES_FISICAS["raio_terra"]
        
        # Grade
        self.dx = PARAMETROS_MODELO["resolucao_x_km"] * 1000  # metros
        self.dy = PARAMETROS_MODELO["resolucao_y_km"] * 1000
        self.K_h = PARAMETROS_MODELO["coeficiente_difusao_horizontal"]

    def calcular_gradiente_pressao(self, campo_pressao, direcao="x"):
        """
        Calcula o gradiente de pressão.
        ∂p/∂x ou ∂p/∂y usando diferenças finitas centradas.
        """
        if direcao == "x":
            gradiente = np.gradient(campo_pressao, self.dx, axis=1)
        elif direcao == "y":
            gradiente = np.gradient(campo_pressao, self.dy, axis=0)
        else:
            raise ValueError("Direção deve ser 'x' ou 'y'")
        return gradiente

    def calcular_adveccao(self, u, v, campo):
        """
        Calcula o termo de advecção: u·∂φ/∂x + v·∂φ/∂y
        usando esquema upwind para estabilidade numérica.
        """
        # Gradientes
        dcampo_dx = np.gradient(campo, self.dx, axis=1)
        dcampo_dy = np.gradient(campo, self.dy, axis=0)
        
        return u * dcampo_dx + v * dcampo_dy

    def calcular_difusao(self, campo):
        """
        Calcula o termo de difusão: K_h · ∇²φ
        Laplaciano usando diferenças finitas.
        """
        ny, nx = campo.shape
        laplaciano = np.zeros_like(campo)
        
        for i in range(1, ny - 1):
            for j in range(1, nx - 1):
                laplaciano[i, j] = (
                    (campo[i+1, j] - 2*campo[i, j] + campo[i-1, j]) / self.dy**2 +
                    (campo[i, j+1] - 2*campo[i, j] + campo[i, j-1]) / self.dx**2
                )
        
        return self.K_h * laplaciano

    def calcular_vorticidade(self, u, v):
        """
        Calcula a vorticidade relativa: ζ = ∂v/∂x - ∂u/∂y
        """
        dv_dx = np.gradient(v, self.dx, axis=1)
        du_dy = np.gradient(u, self.dy, axis=0)
        return dv_dx - du_dy

    def calcular_divergencia(self, u, v):
        """
        Calcula a divergência horizontal: D = ∂u/∂x + ∂v/∂y
        """
        du_dx = np.gradient(u, self.dx, axis=1)
        dv_dy = np.gradient(v, self.dy, axis=0)
        return du_dx + dv_dy

    def passo_temporal_euler(self, u, v, p, T, rho, dt):
        """
        Avança um passo temporal usando o método de Euler.
        
        Equações de movimento:
        du/dt = -u·∂u/∂x - v·∂u/∂y + f·v - (1/ρ)·∂p/∂x + K·∇²u
        dv/dt = -u·∂v/∂x - v·∂v/∂y - f·u - (1/ρ)·∂p/∂y + K·∇²v
        """
        # Termos de advecção
        adveccao_u = self.calcular_adveccao(u, v, u)
        adveccao_v = self.calcular_adveccao(u, v, v)
        
        # Gradiente de pressão
        dp_dx = self.calcular_gradiente_pressao(p, "x")
        dp_dy = self.calcular_gradiente_pressao(p, "y")
        
        # Difusão
        difusao_u = self.calcular_difusao(u)
        difusao_v = self.calcular_difusao(v)
        
        # Parâmetro de Coriolis com plano-beta
        ny, nx = u.shape
        y = np.linspace(-ny//2, ny//2, ny) * self.dy
        f_local = self.f + self.beta * y[:, np.newaxis]
        
        # Tendências
        du_dt = -adveccao_u + f_local * v - (1.0/rho) * dp_dx + difusao_u
        dv_dt = -adveccao_v - f_local * u - (1.0/rho) * dp_dy + difusao_v
        
        # Avançar no tempo
        u_novo = u + dt * du_dt
        v_novo = v + dt * dv_dt
        
        return u_novo, v_novo

    def passo_temporal_runge_kutta_2(self, u, v, p, T, rho, dt):
        """
        Avança um passo temporal usando Runge-Kutta de 2ª ordem (Heun).
        
        k₁ = f(tₙ, yₙ)
        k₂ = f(tₙ + dt, yₙ + dt·k₁)
        yₙ₊₁ = yₙ + (dt/2)·(k₁ + k₂)
        """
        # Passo 1
        u1, v1 = self.passo_temporal_euler(u, v, p, T, rho, dt)
        
        # Passo 2
        u2, v2 = self.passo_temporal_euler(u1, v1, p, T, rho, dt)
        
        # Combinar
        u_novo = u + 0.5 * dt * ((u1 - u)/dt + (u2 - u1)/dt)
        v_novo = v + 0.5 * dt * ((v1 - v)/dt + (v2 - v1)/dt)
        
        return u_novo, v_novo

    def resolver_vento_geostrofico(self, campo_pressao, rho=None):
        """
        Calcula o vento geostrófico (equilíbrio pressão-Coriolis):
        
        u_g = -(1/ρf) · ∂p/∂y
        v_g = (1/ρf) · ∂p/∂x
        """
        if rho is None:
            rho = self.rho_ref
        
        dp_dy = self.calcular_gradiente_pressao(campo_pressao, "y")
        dp_dx = self.calcular_gradiente_pressao(campo_pressao, "x")
        
        u_g = -(1.0 / (rho * self.f)) * dp_dy
        v_g = (1.0 / (rho * self.f)) * dp_dx
        
        return u_g, v_g

    def simular_campo_vento(self, p_inicial, T_inicial, n_passos, dt=None):
        """
        Simula a evolução do campo de vento.
        """
        if dt is None:
            dt = PARAMETROS_MODELO["passo_tempo_segundos"]
        
        ny, nx = p_inicial.shape
        rho = p_inicial / (self.R_d * T_inicial)
        
        # Condição inicial: vento geostrófico
        u, v = self.resolver_vento_geostrofico(p_inicial, rho)
        
        historico_u = [u.copy()]
        historico_v = [v.copy()]
        
        logger.info(f"Simulando campo de vento: {n_passos} passos, dt={dt}s")
        
        for passo in range(n_passos):
            u, v = self.passo_temporal_runge_kutta_2(u, v, p_inicial, T_inicial, rho, dt)
            
            # Condições de contorno (radiação)
            u[0, :] = u[1, :]; u[-1, :] = u[-2, :]
            u[:, 0] = u[:, 1]; u[:, -1] = u[:, -2]
            v[0, :] = v[1, :]; v[-1, :] = v[-2, :]
            v[:, 0] = v[:, 1]; v[:, -1] = v[:, -2]
            
            # Filtro de suavização para estabilidade
            if passo % 10 == 0:
                from scipy.ndimage import uniform_filter
                u = uniform_filter(u, size=3)
                v = uniform_filter(v, size=3)
            
            if passo % 50 == 0:
                historico_u.append(u.copy())
                historico_v.append(v.copy())
        
        logger.info("Simulação de vento concluída")
        return historico_u, historico_v
