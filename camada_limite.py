# -*- coding: utf-8 -*-
"""
Módulo 20 - Camada Limite Planetária (PBL)
Autor: Luiz Tiago Wilcke
Descrição: Física da camada limite atmosférica
"""

import numpy as np
from configuracao import CONSTANTES_FISICAS
from logger_sistema import configurar_logger

logger = configurar_logger("CamadaLimite")


class CamadaLimite:
    """Modela a camada limite planetária."""

    def __init__(self):
        self.g = CONSTANTES_FISICAS["gravidade"]
        self.kappa = CONSTANTES_FISICAS["constante_von_karman"]  # 0.4
        self.c_p = CONSTANTES_FISICAS["calor_especifico_pressao"]

    def calcular_altura_pbl(self, theta_perfil, z_perfil):
        """
        Estima a altura da PBL pelo método do gradiente de θ:
        h_PBL ocorre onde dθ/dz > limiar (inversão térmica).
        """
        dtheta_dz = np.gradient(theta_perfil, z_perfil)
        limiar = 0.01  # K/m
        
        for i in range(1, len(z_perfil)):
            if dtheta_dz[i] > limiar and z_perfil[i] > 200:
                return z_perfil[i]
        
        return 1500  # fallback

    def perfil_vento_log(self, u_star, z, z0, psi_m=0):
        """
        Perfil logarítmico do vento na camada superficial:
        
        u(z) = (u*/κ) · [ln(z/z₀) - Ψ_m(z/L)]
        
        u*: velocidade de fricção, z₀: rugosidade, Ψ_m: correção de estabilidade
        """
        z = np.maximum(z, z0 * 1.1)
        return (u_star / self.kappa) * (np.log(z / z0) - psi_m)

    def calcular_fluxo_calor_sensivel(self, T_superficie, T_ar, u_star, z_ref=2.0, z0=0.1):
        """
        H = ρ · c_p · C_H · u · (T_s - T_a)
        
        C_H: coeficiente de transferência de calor
        """
        rho = 1.225
        C_H = self.kappa**2 / (np.log(z_ref / z0))**2
        return rho * self.c_p * C_H * u_star * (T_superficie - T_ar)

    def calcular_fluxo_calor_latente(self, q_superficie, q_ar, u_star, z_ref=2.0, z0=0.1):
        """
        LE = ρ · L_v · C_E · u · (q_s - q_a)
        """
        rho = 1.225
        L_v = CONSTANTES_FISICAS["calor_latente_vaporizacao"]
        C_E = self.kappa**2 / (np.log(z_ref / z0))**2
        return rho * L_v * C_E * u_star * (q_superficie - q_ar)

    def calcular_comprimento_obukhov(self, u_star, T_ar, H):
        """
        Comprimento de Monin-Obukhov:
        L = -ρ · c_p · T · u*³ / (κ · g · H)
        
        L > 0: estável, L < 0: instável, |L| → ∞: neutro
        """
        rho = 1.225
        if abs(H) < 1e-6:
            return 1e10  # neutro
        return -(rho * self.c_p * (T_ar + 273.15) * u_star**3) / (self.kappa * self.g * H)

    def classificar_estabilidade(self, z, L):
        """Classifica estabilidade atmosférica via z/L."""
        zL = z / L if abs(L) > 0 else 0
        
        if zL > 1:
            return "Muito Estável"
        elif zL > 0.1:
            return "Estável"
        elif abs(zL) <= 0.1:
            return "Neutro"
        elif zL > -1:
            return "Instável"
        else:
            return "Muito Instável (Convectivo)"

    def difusividade_turbulenta(self, z, u_star, L, h_pbl):
        """
        Difusividade turbulenta (K):
        K(z) = κ · u* · z · φ_h⁻¹(z/L)   para z < h_PBL
        """
        zL = z / L if abs(L) > 0 else 0
        
        if zL >= 0:  # Estável
            phi_h_inv = 1 / (1 + 5 * zL)
        else:  # Instável
            phi_h_inv = (1 - 16 * zL)**0.5
        
        K = self.kappa * u_star * z * phi_h_inv
        
        # Limitar dentro da PBL
        if z > h_pbl:
            K *= np.exp(-(z - h_pbl) / 500)
        
        return max(K, 0.1)
