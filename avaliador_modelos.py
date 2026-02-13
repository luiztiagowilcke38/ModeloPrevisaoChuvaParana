# -*- coding: utf-8 -*-
"""
Módulo 36 - Avaliador de Modelos
Autor: Luiz Tiago Wilcke
Descrição: Métricas de avaliação e comparação de modelos
"""

import numpy as np
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                            r2_score, explained_variance_score)
from logger_sistema import configurar_logger

logger = configurar_logger("AvaliadorModelos")


class AvaliadorModelos:
    """Avaliação e comparação de modelos de previsão."""

    def calcular_metricas(self, y_real, y_previsto, nome_modelo=""):
        """Calcula todas as métricas de avaliação."""
        y_real = np.asarray(y_real).flatten()
        y_previsto = np.asarray(y_previsto).flatten()
        
        # Remover NaN
        mask = ~(np.isnan(y_real) | np.isnan(y_previsto))
        y_r = y_real[mask]
        y_p = y_previsto[mask]
        
        if len(y_r) == 0:
            return {}
        
        rmse = np.sqrt(mean_squared_error(y_r, y_p))
        mae = mean_absolute_error(y_r, y_p)
        r2 = r2_score(y_r, y_p)
        
        # MAPE (evitar divisão por zero)
        mascara_pos = y_r > 0
        mape = np.mean(np.abs((y_r[mascara_pos] - y_p[mascara_pos]) / y_r[mascara_pos])) * 100 if mascara_pos.sum() > 0 else np.nan
        
        # Nash-Sutcliffe Efficiency
        nse = 1 - np.sum((y_r - y_p)**2) / np.sum((y_r - y_r.mean())**2) if y_r.std() > 0 else 0
        
        # Bias
        bias = np.mean(y_p - y_r)
        
        # Correlação
        correlacao = np.corrcoef(y_r, y_p)[0, 1] if len(y_r) > 1 else 0
        
        # Index of agreement (Willmott)
        d = 1 - np.sum((y_r - y_p)**2) / np.sum((np.abs(y_p - y_r.mean()) + np.abs(y_r - y_r.mean()))**2) if y_r.std() > 0 else 0
        
        metricas = {
            "RMSE": round(rmse, 4), "MAE": round(mae, 4),
            "R²": round(r2, 4), "MAPE": round(mape, 2) if not np.isnan(mape) else None,
            "NSE": round(nse, 4), "Bias": round(bias, 4),
            "Correlação": round(correlacao, 4), "Willmott_d": round(d, 4),
            "n_amostras": len(y_r)
        }
        
        if nome_modelo:
            logger.info(f"Métricas {nome_modelo}: RMSE={rmse:.3f}, R²={r2:.3f}, NSE={nse:.3f}")
        
        return metricas

    def comparar_modelos(self, y_real, previsoes_modelos):
        """Compara múltiplos modelos."""
        resultados = {}
        for nome, previsao in previsoes_modelos.items():
            resultados[nome] = self.calcular_metricas(y_real, previsao, nome)
        
        # Ranking
        modelos_r2 = sorted(resultados.items(), key=lambda x: x[1].get("R²", -999), reverse=True)
        ranking = {nome: i+1 for i, (nome, _) in enumerate(modelos_r2)}
        
        for nome in resultados:
            resultados[nome]["ranking_R²"] = ranking[nome]
        
        return resultados

    def avaliar_precipitacao_binaria(self, observado, previsto, limiar=0.1):
        """Métricas para previsão de ocorrência de chuva (sim/não)."""
        obs = (np.asarray(observado) > limiar).astype(int)
        prev = (np.asarray(previsto) > limiar).astype(int)
        
        TP = np.sum((obs == 1) & (prev == 1))
        TN = np.sum((obs == 0) & (prev == 0))
        FP = np.sum((obs == 0) & (prev == 1))
        FN = np.sum((obs == 1) & (prev == 0))
        
        POD = TP / (TP + FN) if (TP + FN) > 0 else 0  # Probability of Detection
        FAR = FP / (TP + FP) if (TP + FP) > 0 else 0  # False Alarm Ratio
        CSI = TP / (TP + FN + FP) if (TP + FN + FP) > 0 else 0  # Critical Success Index
        HSS = 2*(TP*TN - FP*FN) / ((TP+FN)*(FN+TN) + (TP+FP)*(FP+TN)) if ((TP+FN)*(FN+TN) + (TP+FP)*(FP+TN)) > 0 else 0  # Heidke Skill Score
        
        return {"POD": round(POD, 3), "FAR": round(FAR, 3),
                "CSI": round(CSI, 3), "HSS": round(HSS, 3),
                "TP": int(TP), "TN": int(TN), "FP": int(FP), "FN": int(FN)}
