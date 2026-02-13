# -*- coding: utf-8 -*-
"""
Script de Geração dos 20 Gráficos
Autor: Luiz Tiago Wilcke
Descrição: Gera todos os 20 gráficos do modelo com dados realistas sintéticos
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configuracao import DIRETORIO_GRAFICOS
from municipios_parana import gerar_municipios_completos

# Criar subdiretórios
for sub in ["mapas", "temporais", "estatisticos", "modelos"]:
    os.makedirs(os.path.join(DIRETORIO_GRAFICOS, sub), exist_ok=True)

print("=" * 60)
print("  🌧️  GERANDO 20 GRÁFICOS AVANÇADOS  🌧️")
print("  Autor: Luiz Tiago Wilcke")
print("=" * 60)

# =====================================================================
# DADOS SINTÉTICOS REALISTAS PARA OS GRÁFICOS
# =====================================================================
np.random.seed(42)

municipios_df = gerar_municipios_completos()
municipios = municipios_df.to_dict("records")
n_mun = min(len(municipios), 100)
lats = np.array([m["latitude"] for m in municipios[:n_mun]])
lons = np.array([m["longitude"] for m in municipios[:n_mun]])
elev = np.array([m.get("altitude", 500 + np.random.normal(0, 200)) for m in municipios[:n_mun]])

# Série diária de precipitação (2 anos de dados)
n_dias = 730
datas = pd.date_range("2023-01-01", periods=n_dias, freq="D")
dia_ano = datas.dayofyear.values

# Precipitação com sazonalidade realista (mais chuva no verão)
prob_chuva = 0.35 + 0.25 * np.sin(2 * np.pi * (dia_ano - 30) / 365)
precipitacao = np.where(
    np.random.random(n_dias) < prob_chuva,
    np.random.gamma(2.5, 8, n_dias),
    0
)

# Temperatura com ciclo sazonal
temperatura = 22 + 6 * np.sin(2 * np.pi * (dia_ano - 30) / 365) + np.random.normal(0, 2, n_dias)

# Umidade relativa
umidade = 65 + 15 * np.sin(2 * np.pi * (dia_ano - 30) / 365) + np.random.normal(0, 8, n_dias)
umidade = np.clip(umidade, 25, 100)

# Precipitação espacial por município
precip_media_anual = 1300 + 200 * np.sin(np.radians(lons + 52) * 5) + np.random.normal(0, 100, n_mun)
anomalias = np.random.normal(0, 60, n_mun)

# Vento
u_vento = np.random.normal(2, 2, n_mun)
v_vento = np.random.normal(-1, 2, n_mun)
vel_vento = np.sqrt(u_vento**2 + v_vento**2)

# Temperatura espacial
temp_espacial = 20 + (lats + 25) * 2.5 + np.random.normal(0, 1, n_mun)

graficos_gerados = []

# =====================================================================
# GRÁFICOS ESPACIAIS (1-5)
# =====================================================================
print("\n📍 Gerando gráficos espaciais (1-5)...")

from graficos_espaciais import GraficosEspaciais
ge = GraficosEspaciais()

# Gráfico 1
try:
    g = ge.grafico_01_mapa_precipitacao_media(lats, lons, precip_media_anual, municipios)
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 1: Mapa Precipitação Média → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 1 falhou: {e}")

# Gráfico 2
try:
    g = ge.grafico_02_mapa_anomalias(lats, lons, anomalias)
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 2: Mapa Anomalias → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 2 falhou: {e}")

# Gráfico 3
try:
    g = ge.grafico_03_campo_vento(lats, lons, u_vento, v_vento, vel_vento)
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 3: Campo de Vento → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 3 falhou: {e}")

# Gráfico 4
try:
    g = ge.grafico_04_mapa_temperatura(lats, lons, temp_espacial)
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 4: Mapa Temperatura → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 4 falhou: {e}")

# Gráfico 5
try:
    g = ge.grafico_05_mapa_elevacao(lats, lons, elev)
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 5: Mapa Elevação → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 5 falhou: {e}")


# =====================================================================
# GRÁFICOS TEMPORAIS (6-10)
# =====================================================================
print("\n📈 Gerando gráficos temporais (6-10)...")

from graficos_temporais import GraficosTemporais
gt = GraficosTemporais()

# Gráfico 6
try:
    mm30 = pd.Series(precipitacao).rolling(30, min_periods=1).mean().values
    g = gt.grafico_06_serie_precipitacao(datas, precipitacao, mm30)
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 6: Série de Precipitação → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 6 falhou: {e}")

# Gráfico 7 - Decomposição STL
try:
    from statsmodels.tsa.seasonal import seasonal_decompose
    serie_mensal = pd.Series(precipitacao[:365]).rolling(7, min_periods=1).mean()
    decomp = seasonal_decompose(serie_mensal.dropna(), model="additive", period=30)
    decomposicao = {
        "observado": decomp.observed.values,
        "tendencia": decomp.trend.values,
        "sazonal": decomp.seasonal.values,
        "residuo": decomp.resid.values,
    }
    g = gt.grafico_07_decomposicao_sazonal(decomposicao)
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 7: Decomposição STL → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 7 falhou: {e}")

# Gráfico 8 - Ciclo anual
try:
    df_temp = pd.DataFrame({"precipitacao": precipitacao, "mes": datas.month})
    meses_dados = {m: df_temp.loc[df_temp["mes"] == m, "precipitacao"].values for m in range(1, 13)}
    g = gt.grafico_08_ciclo_anual(meses_dados)
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 8: Ciclo Anual → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 8 falhou: {e}")

# Gráfico 9 - Climatologia
try:
    medias = [np.mean(meses_dados[m]) for m in range(1, 13)]
    desvios = [np.std(meses_dados[m]) for m in range(1, 13)]
    g = gt.grafico_09_climatologia(list(range(1, 13)), medias, desvios)
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 9: Climatologia → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 9 falhou: {e}")

# Gráfico 10 - ACF/PACF
try:
    from statsmodels.tsa.stattools import acf, pacf
    serie_valida = precipitacao[precipitacao > 0][:200]
    acf_vals = acf(serie_valida, nlags=40, fft=True)
    pacf_vals = pacf(serie_valida, nlags=40)
    g = gt.grafico_10_acf_pacf(acf_vals, pacf_vals, nlags=40)
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 10: ACF/PACF → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 10 falhou: {e}")


# =====================================================================
# GRÁFICOS ESTATÍSTICOS (11-15)
# =====================================================================
print("\n📊 Gerando gráficos estatísticos (11-15)...")

from graficos_estatisticos import GraficosEstatisticos
ges = GraficosEstatisticos()

# Gráfico 11 - Distribuição
try:
    g = ges.grafico_11_distribuicao_precipitacao(precipitacao)
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 11: Distribuição Precipitação → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 11 falhou: {e}")

# Gráfico 12 - Q-Q Plot
try:
    g = ges.grafico_12_qqplot(precipitacao[precipitacao > 0])
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 12: Q-Q Plot → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 12 falhou: {e}")

# Gráfico 13 - Valores extremos
try:
    # Máximos anuais simulados
    maximos_anuais = np.sort(precipitacao)[-30:]
    niveis_retorno = {"2_anos": 45, "5_anos": 68, "10_anos": 82, "25_anos": 102, "50_anos": 118, "100_anos": 135}
    g = ges.grafico_13_valores_extremos(maximos_anuais, niveis_retorno, [2, 5, 10, 25, 50, 100])
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 13: Valores Extremos → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 13 falhou: {e}")

# Gráfico 14 - Posterior Bayesiano (MCMC simulado)
try:
    # Simular amostras MCMC para distribuição Gamma
    precip_pos = precipitacao[precipitacao > 0]
    alpha_est = np.mean(precip_pos)**2 / np.var(precip_pos)
    beta_est = np.var(precip_pos) / np.mean(precip_pos)
    amostras_mcmc = np.column_stack([
        np.random.normal(alpha_est, 0.3, 5000),
        np.random.normal(beta_est, 0.5, 5000)
    ])
    g = ges.grafico_14_posterior_bayesiano(amostras_mcmc, ["α (forma)", "β (escala)"])
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 14: Posterior Bayesiano → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 14 falhou: {e}")

# Gráfico 15 - Wavelet
try:
    import pywt
    scales = np.arange(1, 64)
    coefs, freqs = pywt.cwt(precipitacao[:365], scales, "morl")
    potencia = np.abs(coefs)**2
    g = ges.grafico_15_wavelet(potencia, scales, "Escalograma Wavelet - Precipitação")
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 15: Escalograma Wavelet → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 15 falhou: {e}")


# =====================================================================
# GRÁFICOS DE MODELOS (16-20)
# =====================================================================
print("\n🤖 Gerando gráficos de modelos (16-20)...")

from graficos_modelos import GraficosModelos
gm = GraficosModelos()

# Preparar dados de "modelos" (simulados)
n_teste = 200
y_real = precipitacao[-n_teste:]

# Simular previsões de vários modelos (com diferentes níveis de acurácia)
ruido_rf = np.random.normal(0, 3, n_teste)
ruido_xgb = np.random.normal(0, 2.5, n_teste)
ruido_mlp = np.random.normal(0, 4, n_teste)
ruido_ens = np.random.normal(0, 2, n_teste)

y_rf = np.maximum(y_real * 0.85 + ruido_rf + 1, 0)
y_xgb = np.maximum(y_real * 0.9 + ruido_xgb + 0.5, 0)
y_mlp = np.maximum(y_real * 0.8 + ruido_mlp + 2, 0)
y_ens = np.maximum(y_real * 0.92 + ruido_ens + 0.3, 0)

def calcular_metricas(real, prev, nome):
    mask = ~(np.isnan(real) | np.isnan(prev))
    r, p = real[mask], prev[mask]
    rmse = np.sqrt(np.mean((r - p)**2))
    mae = np.mean(np.abs(r - p))
    ss = np.sum((r - r.mean())**2)
    r2 = 1 - np.sum((r - p)**2) / ss if ss > 0 else 0
    nse = r2
    corr = np.corrcoef(r, p)[0, 1] if len(r) > 1 else 0
    d = 1 - np.sum((r - p)**2) / np.sum((np.abs(p - r.mean()) + np.abs(r - r.mean()))**2) if ss > 0 else 0
    return {"RMSE": round(rmse, 3), "MAE": round(mae, 3), "R²": round(r2, 3), "NSE": round(nse, 3),
            "Correlação": round(corr, 3), "Willmott_d": round(d, 3)}

metricas = {
    "Random Forest": calcular_metricas(y_real, y_rf, "RF"),
    "XGBoost": calcular_metricas(y_real, y_xgb, "XGB"),
    "Rede Neural": calcular_metricas(y_real, y_mlp, "MLP"),
    "Ensemble": calcular_metricas(y_real, y_ens, "ENS"),
}

# Gráfico 16 - Comparação de modelos (radar)
try:
    g = gm.grafico_16_comparacao_modelos(metricas)
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 16: Comparação de Modelos → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 16 falhou: {e}")

# Gráfico 17 - Previsão vs Observação
try:
    ic_inf = y_ens - 2 * np.abs(ruido_ens)
    ic_sup = y_ens + 2 * np.abs(ruido_ens)
    g = gm.grafico_17_previsao_serie(y_real, y_ens, ic_inf, ic_sup)
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 17: Previsão vs Observação → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 17 falhou: {e}")

# Gráfico 18 - Scatter obs vs prev
try:
    g = gm.grafico_18_scatter_observado_previsto(y_real, y_ens, metricas["Ensemble"])
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 18: Scatter Obs vs Prev → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 18 falhou: {e}")

# Gráfico 19 - Importância features
try:
    nomes_features = np.array([
        "temperatura_media", "umidade_relativa", "precipitacao_lag1", "precipitacao_lag7",
        "velocidade_vento", "pressao_atmosferica", "radiacao_solar", "elevacao",
        "mes_sin", "mes_cos", "dia_ano_sin", "dia_ano_cos",
        "temperatura_maxima", "temperatura_minima", "temp_x_umidade",
        "precip_acum_7d", "precip_acum_30d", "media_movel_5d",
        "variabilidade_temp", "deficit_pressao_vapor"
    ])
    importancias = np.array([0.18, 0.15, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05,
                            0.04, 0.03, 0.025, 0.02, 0.018, 0.015, 0.012,
                            0.01, 0.008, 0.007, 0.005, 0.003])
    g = gm.grafico_19_importancia_features(nomes_features, importancias, top_n=20)
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 19: Importância Features → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 19 falhou: {e}")

# Gráfico 20 - Previsão por município
try:
    nomes_mun = ["Curitiba", "Londrina", "Maringá", "Foz do Iguaçu",
                 "Ponta Grossa", "Cascavel", "Guarapuava", "Paranaguá", "Umuarama"]
    previsoes_mun = []
    for i, nome in enumerate(nomes_mun):
        base = 5 + 3 * np.sin(2 * np.pi * np.arange(30) / 30) + np.random.gamma(1.5, 3, 30)
        previsoes_mun.append(base)
    g = gm.grafico_20_previsao_municipios(nomes_mun, previsoes_mun)
    graficos_gerados.append(g)
    print(f"   ✅ Gráfico 20: Previsão Municípios → {g}")
except Exception as e:
    print(f"   ❌ Gráfico 20 falhou: {e}")

# =====================================================================
# RESUMO
# =====================================================================
print(f"\n{'=' * 60}")
print(f"  ✅ GRÁFICOS GERADOS: {len(graficos_gerados)}/20")
print(f"  📁 Diretório: {DIRETORIO_GRAFICOS}")
print(f"{'=' * 60}")
for g in graficos_gerados:
    print(f"   📊 {os.path.basename(g)}")
print()
