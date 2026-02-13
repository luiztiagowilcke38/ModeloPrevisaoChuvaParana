# -*- coding: utf-8 -*-
"""
Módulo 19 - Solvers Numéricos
Autor: Luiz Tiago Wilcke
Descrição: Métodos numéricos para resolver EDPs atmosféricas:
           Runge-Kutta, Crank-Nicolson, operador splitting
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded
from logger_sistema import configurar_logger

logger = configurar_logger("SolverNumerico")


class SolverNumerico:
    """Métodos numéricos para equações diferenciais."""

    def runge_kutta_4(self, funcao, y0, t_span, dt):
        """
        Método de Runge-Kutta de 4ª ordem clássico:
        
        k₁ = f(tₙ, yₙ)
        k₂ = f(tₙ + dt/2, yₙ + dt/2·k₁)
        k₃ = f(tₙ + dt/2, yₙ + dt/2·k₂)
        k₄ = f(tₙ + dt, yₙ + dt·k₃)
        yₙ₊₁ = yₙ + (dt/6)·(k₁ + 2k₂ + 2k₃ + k₄)
        """
        t0, tf = t_span
        n_passos = int((tf - t0) / dt)
        
        t = np.linspace(t0, tf, n_passos + 1)
        y = np.zeros((n_passos + 1, len(y0)))
        y[0] = y0
        
        for i in range(n_passos):
            k1 = funcao(t[i], y[i])
            k2 = funcao(t[i] + dt/2, y[i] + dt/2 * k1)
            k3 = funcao(t[i] + dt/2, y[i] + dt/2 * k2)
            k4 = funcao(t[i] + dt, y[i] + dt * k3)
            
            y[i+1] = y[i] + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)
        
        return t, y

    def crank_nicolson_1d(self, u0, dx, dt, n_passos, coef_difusao, fonte=None):
        """
        Método de Crank-Nicolson para equação de difusão 1D:
        
        ∂u/∂t = D · ∂²u/∂x² + S(x,t)
        
        (I - dt/2·A)·u^{n+1} = (I + dt/2·A)·u^n + dt·S
        
        Método implícito de 2ª ordem no tempo e no espaço.
        """
        n_pontos = len(u0)
        sigma = coef_difusao * dt / (2 * dx**2)
        
        u = u0.copy()
        historico = [u.copy()]
        
        for passo in range(n_passos):
            # Lado direito (explícito)
            rhs = np.zeros(n_pontos)
            rhs[0] = u[0]
            rhs[-1] = u[-1]
            
            for j in range(1, n_pontos - 1):
                rhs[j] = sigma * u[j-1] + (1 - 2*sigma) * u[j] + sigma * u[j+1]
            
            if fonte is not None:
                rhs += dt * fonte
            
            # Lado esquerdo (implícito) - sistema tridiagonal
            diagonal_inferior = -sigma * np.ones(n_pontos - 1)
            diagonal_principal = (1 + 2*sigma) * np.ones(n_pontos)
            diagonal_superior = -sigma * np.ones(n_pontos - 1)
            
            # Condições de contorno
            diagonal_principal[0] = 1; diagonal_superior[0] = 0
            diagonal_principal[-1] = 1; diagonal_inferior[-1] = 0
            
            # Resolver sistema tridiagonal (Thomas algorithm)
            u = self._resolver_tridiagonal(
                diagonal_inferior, diagonal_principal, diagonal_superior, rhs
            )
            
            if passo % max(1, n_passos // 10) == 0:
                historico.append(u.copy())
        
        historico.append(u.copy())
        return np.array(historico)

    def _resolver_tridiagonal(self, a, b, c, d):
        """
        Algoritmo de Thomas para sistema tridiagonal.
        a: diagonal inferior, b: diagonal principal, c: diagonal superior, d: lado direito
        """
        n = len(d)
        c_mod = np.zeros(n)
        d_mod = np.zeros(n)
        x = np.zeros(n)
        
        c_mod[0] = c[0] / b[0]
        d_mod[0] = d[0] / b[0]
        
        for i in range(1, n):
            ci = c[i-1] if i < len(c) else 0
            m = b[i] - a[i-1] * c_mod[i-1]
            if abs(m) < 1e-15:
                m = 1e-15
            c_mod[i] = (c[i-1] if i < len(c) else 0) / m
            d_mod[i] = (d[i] - a[i-1] * d_mod[i-1]) / m
        
        x[-1] = d_mod[-1]
        for i in range(n - 2, -1, -1):
            x[i] = d_mod[i] - c_mod[i] * x[i+1]
        
        return x

    def operador_splitting_strang(self, campo, dt, operador_adveccao, operador_difusao, operador_fonte):
        """
        Strang Splitting para separar operadores:
        
        L(dt) ≈ L_A(dt/2) · L_D(dt) · L_A(dt/2)
        
        onde L_A é advecção, L_D é difusão.
        Método de 2ª ordem no tempo.
        """
        # Meia advecção
        campo = operador_adveccao(campo, dt/2)
        
        # Difusão completa
        campo = operador_difusao(campo, dt)
        
        # Meia advecção
        campo = operador_adveccao(campo, dt/2)
        
        # Termos fonte
        campo = operador_fonte(campo, dt)
        
        return campo

    def leapfrog(self, funcao, y_anterior, y_atual, t, dt):
        """
        Método Leapfrog (usado em modelos atmosféricos):
        
        y_{n+1} = y_{n-1} + 2·dt·f(t_n, y_n)
        
        Segundo ordem, mas pode ter modo computacional.
        """
        tendencia = funcao(t, y_atual)
        y_proximo = y_anterior + 2 * dt * tendencia
        return y_proximo

    def filtro_robert_asselin(self, y_anterior, y_atual, y_proximo, nu=0.05):
        """
        Filtro de Robert-Asselin para suprimir modo computacional do Leapfrog:
        
        ȳ_n = y_n + (ν/2)·(y_{n-1} - 2·y_n + y_{n+1})
        """
        return y_atual + (nu / 2) * (y_anterior - 2 * y_atual + y_proximo)

    def verificar_CFL(self, u_max, dx, dt):
        """
        Verifica a condição CFL (Courant-Friedrichs-Lewy):
        
        CFL = u_max · dt / dx ≤ 1
        """
        cfl = abs(u_max) * dt / dx
        estavel = cfl <= 1.0
        
        if not estavel:
            logger.warning(f"Condição CFL violada! CFL = {cfl:.3f} > 1.0")
            dt_sugerido = 0.8 * dx / abs(u_max)
            logger.warning(f"dt sugerido: {dt_sugerido:.1f} s")
        
        return cfl, estavel

    def resolver_edo_scipy(self, funcao, y0, t_span, metodo="RK45"):
        """Wrapper para solve_ivp do SciPy."""
        resultado = solve_ivp(
            funcao, t_span, y0,
            method=metodo,
            dense_output=True,
            max_step=300,
            rtol=1e-6,
            atol=1e-8
        )
        return resultado
