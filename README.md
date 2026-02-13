# 🌧️ Modelo de Previsão de Chuva para o Estado do Paraná

**Autor:** Luiz Tiago Wilcke

---

## Descrição

Modelo meteorológico avançado para previsão de precipitação em todos os 399 municípios do Estado do Paraná, Brasil. O sistema integra equações diferenciais atmosféricas, estatística avançada, Machine Learning e dados reais de fontes como INMET e NASA POWER.

O projeto é composto por **50 módulos Python** organizados em:
- 🏗️ **Infraestrutura** (5 módulos): Configuração, utilitários, logging, exceções, banco de dados
- 📡 **Coleta de Dados** (8 módulos): INMET, NASA POWER, elevação, municípios, processamento, interpolação, features, validação
- 🌪️ **Equações Diferenciais** (8 módulos): Navier-Stokes, continuidade, termodinâmica, umidade, convecção, solver numérico, camada limite, radiação
- 📊 **Estatística** (8 módulos): ARIMA/SARIMA, Bayesiana, valores extremos, cópulas, wavelets, regressão espacial, processos estocásticos, testes de hipóteses
- 🤖 **Machine Learning** (7 módulos): Random Forest, Rede Neural, LSTM, XGBoost, Filtro de Kalman, Ensemble, Avaliador
- 📈 **Visualização** (5 módulos): Gráficos base, espaciais, temporais, estatísticos, modelos
- 🔗 **Integração** (9 módulos): PCA, clusters, modelo numérico integrado, modelo estatístico integrado, modelo ML integrado, relatórios, pipeline de coleta, pipeline de previsão, pipeline principal

---

## Formulação Matemática

### 1. Equações de Navier-Stokes Atmosféricas (Equações Primitivas)

As equações primitivas da atmosfera governam a dinâmica dos fluidos atmosféricos:

**Componente zonal (u):**

```math
\frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} + v \frac{\partial u}{\partial y} - fv = -\frac{1}{\rho}\frac{\partial p}{\partial x} + K_h \nabla^2 u
```

**Componente meridional (v):**

```math
\frac{\partial v}{\partial t} + u \frac{\partial v}{\partial x} + v \frac{\partial v}{\partial y} + fu = -\frac{1}{\rho}\frac{\partial p}{\partial y} + K_h \nabla^2 v
```

Onde $f = 2\Omega \sin\varphi$ é o parâmetro de Coriolis, com aproximação de plano-$\beta$:

```math
f(y) = f_0 + \beta y, \quad \beta = \frac{2\Omega \cos\varphi_0}{R_T}
```

**Vento Geostrófico** (equilíbrio Coriolis-pressão):

```math
u_g = -\frac{1}{\rho f}\frac{\partial p}{\partial y}, \quad v_g = \frac{1}{\rho f}\frac{\partial p}{\partial x}
```

---

### 2. Equação da Continuidade de Massa e Umidade

**Conservação de massa:**

```math
\frac{\partial \rho}{\partial t} + \nabla \cdot (\rho \mathbf{V}) = 0
```

**Transporte de umidade:**

```math
\frac{\partial q}{\partial t} + u\frac{\partial q}{\partial x} + v\frac{\partial q}{\partial y} = K\nabla^2 q + E - C
```

**Convergência de fluxo de umidade:**

```math
C_q = -\nabla \cdot (q\mathbf{V}) = -\left(\frac{\partial(qu)}{\partial x} + \frac{\partial(qv)}{\partial y}\right)
```

**Água precipitável:**

```math
PW = \frac{1}{g}\int_0^{p_s} q \, dp
```

**Fluxo de umidade integrado verticalmente (IVT):**

```math
|IVT| = \sqrt{IVT_u^2 + IVT_v^2}, \quad IVT_u = \frac{1}{g}\int q \cdot u \, dp
```

---

### 3. Termodinâmica Atmosférica

**Equação de Clausius-Clapeyron:**

```math
\frac{de_s}{dT} = \frac{L_v \cdot e_s}{R_v \cdot T^2}
```

Forma integrada (Bolton):

```math
e_s(T) = 6{,}112 \cdot \exp\left(\frac{17{,}67 \, T}{T + 243{,}5}\right) \quad [\text{hPa}]
```

**Temperatura potencial equivalente:**

```math
\theta_e = \theta \cdot \exp\left(\frac{L_v \cdot w_s}{c_p \cdot T}\right)
```

**CAPE (Convective Available Potential Energy):**

```math
CAPE = \int_{LFC}^{EL} g \, \frac{T_{v,\text{parcela}} - T_{v,\text{ambiente}}}{T_{v,\text{ambiente}}} \, dz
```

**CIN (Convective Inhibition):**

```math
CIN = \int_{\text{sup}}^{LFC} g \, \frac{T_{v,\text{ambiente}} - T_{v,\text{parcela}}}{T_{v,\text{ambiente}}} \, dz
```

**Taxa de resfriamento adiabático úmido (saturado):**

```math
\Gamma_m = \Gamma_d \cdot \frac{1 + \dfrac{L_v \, w_s}{R_d \, T}}{1 + \dfrac{\varepsilon \, L_v^2 \, w_s}{c_p \, R_d \, T^2}}
```

---

### 4. Evapotranspiração (Penman-Monteith FAO-56)

```math
ET_0 = \frac{0{,}408 \, \Delta \, (R_n - G) + \gamma \, \dfrac{900}{T+273} \, u_2 \, (e_s - e_a)}{\Delta + \gamma \, (1 + 0{,}34 \, u_2)}
```

Onde:
- $\Delta$ = inclinação da curva de pressão de vapor (kPa/°C)
- $R_n$ = radiação líquida (MJ/m²/dia)
- $G$ = fluxo de calor do solo (MJ/m²/dia)
- $\gamma$ = constante psicrométrica (kPa/°C)
- $u_2$ = velocidade do vento a 2 m (m/s)
- $e_s - e_a$ = déficit de pressão de vapor (kPa)

---

### 5. Radiação Solar

**Radiação extraterrestre (topo da atmosfera):**

```math
R_a = \frac{24 \times 60}{\pi} \, S_0 \cdot d_r \left[\omega_s \sin\varphi \sin\delta + \cos\varphi \cos\delta \sin\omega_s\right]
```

**Balanço de radiação líquida:**

```math
R_n = (1-\alpha) \, R_{s}^{\downarrow} + \varepsilon_a \, \sigma \, T_a^4 - \varepsilon_s \, \sigma \, T_s^4
```

Onde $\alpha$ é o albedo, $\sigma$ é a constante de Stefan-Boltzmann, e $\varepsilon$ é a emissividade.

---

### 6. Camada Limite Planetária

**Perfil logarítmico do vento (Monin-Obukhov):**

```math
u(z) = \frac{u_*}{\kappa}\left[\ln\left(\frac{z}{z_0}\right) - \Psi_m\left(\frac{z}{L}\right)\right]
```

**Comprimento de Monin-Obukhov:**

```math
L = -\frac{\rho \, c_p \, T \, u_*^3}{\kappa \, g \, H}
```

Onde $u_*$ é a velocidade de fricção, $\kappa \approx 0{,}4$ é a constante de von Kármán, e $H$ é o fluxo de calor sensível.

---

### 7. Modelo de Convecção (Kain-Fritsch)

**Fluxo de massa convectivo:**

```math
M_{\text{base}} = \rho_{\text{base}} \cdot w_{\text{base}} \cdot A, \quad w_{\text{base}} = \sqrt{2 \cdot CAPE}
```

**Autoconversão de Kessler (gotículas → gotas de chuva):**

```math
\frac{dq_r}{dt} = \max\left(0, \, \alpha \, (q_c - q_{c,\text{crit}})\right)
```

Onde $\alpha \approx 0{,}001 \, \text{s}^{-1}$ e $q_{c,\text{crit}} \approx 0{,}5 \, \text{g/kg}$.

---

### 8. Métodos Numéricos

**Runge-Kutta de 4ª ordem (RK4):**

```math
y_{n+1} = y_n + \frac{\Delta t}{6}\left(k_1 + 2k_2 + 2k_3 + k_4\right)
```

```math
k_1 = f(t_n,\, y_n), \quad k_2 = f\!\left(t_n + \tfrac{\Delta t}{2},\, y_n + \tfrac{\Delta t}{2}\,k_1\right)
```

```math
k_3 = f\!\left(t_n + \tfrac{\Delta t}{2},\, y_n + \tfrac{\Delta t}{2}\,k_2\right), \quad k_4 = f(t_n + \Delta t,\, y_n + \Delta t\,k_3)
```

**Crank-Nicolson (difusão implícita, 2ª ordem):**

```math
\left(I - \frac{\Delta t}{2} A\right) u^{n+1} = \left(I + \frac{\Delta t}{2} A\right) u^n + \Delta t \cdot S
```

**Filtro de Robert-Asselin (supressão de modo computacional do Leapfrog):**

```math
\bar{y}_n = y_n + \frac{\nu}{2}\left(y_{n-1} - 2y_n + y_{n+1}\right)
```

**Condição de estabilidade CFL (Courant-Friedrichs-Lewy):**

```math
CFL = \frac{u_{\max} \cdot \Delta t}{\Delta x} \leq 1
```

---

### 9. Modelos Estatísticos

**SARIMA — Seasonal ARIMA:**

```math
\Phi_P(B^s) \, \phi_p(B) \, (1-B)^d \, (1-B^s)^D \, X_t = \Theta_Q(B^s) \, \theta_q(B) \, \epsilon_t
```

Onde $B$ é o operador de defasagem ($B^k X_t = X_{t-k}$), $s$ é a sazonalidade, e $\epsilon_t \sim N(0, \sigma^2)$.

**Distribuição GEV (Generalized Extreme Value):**

```math
F(x) = \exp\left\{-\left[1 + \xi \, \frac{x - \mu}{\sigma}\right]^{-1/\xi}\right\}
```

| Parâmetro | Significado |
|-----------|-------------|
| $\mu$ | Localização |
| $\sigma > 0$ | Escala |
| $\xi$ | Forma (Fréchet se $\xi > 0$, Gumbel se $\xi = 0$, Weibull se $\xi < 0$) |

**Nível de retorno para período $T$:**

```math
x_T = \mu + \frac{\sigma}{\xi}\left\{\left[-\ln\left(1 - \frac{1}{T}\right)\right]^{-\xi} - 1\right\}
```

**Inferência Bayesiana — Teorema de Bayes:**

```math
P(\theta \mid D) \propto P(D \mid \theta) \cdot P(\theta)
```

**Algoritmo Metropolis-Hastings — Razão de aceitação:**

```math
r = \frac{P(\theta^* \mid D)}{P(\theta_{\text{atual}} \mid D)}, \quad P(\text{aceitar}) = \min(1, \, r)
```

**Cópula Gaussiana bivariada:**

```math
C(u_1, u_2) = \Phi_2\!\left(\Phi^{-1}(u_1), \, \Phi^{-1}(u_2); \, \rho\right)
```

**Cópula de Clayton (dependência caudal inferior):**

```math
C(u_1, u_2) = \left(u_1^{-\theta} + u_2^{-\theta} - 1\right)^{-1/\theta}
```

**Índice I de Moran (autocorrelação espacial):**

```math
I = \frac{N}{S_0} \cdot \frac{\displaystyle\sum_i \sum_j w_{ij}(x_i - \bar{x})(x_j - \bar{x})}{\displaystyle\sum_i (x_i - \bar{x})^2}
```

---

### 10. Filtro de Kalman

**Etapa de Predição:**

```math
\hat{x}_{k|k-1} = F \, \hat{x}_{k-1|k-1}
```

```math
P_{k|k-1} = F \, P_{k-1|k-1} \, F^T + Q
```

**Etapa de Atualização:**

```math
K_k = P_{k|k-1} \, H^T \left(H \, P_{k|k-1} \, H^T + R\right)^{-1}
```

```math
\hat{x}_{k|k} = \hat{x}_{k|k-1} + K_k \left(z_k - H \, \hat{x}_{k|k-1}\right)
```

```math
P_{k|k} = (I - K_k \, H) \, P_{k|k-1}
```

Onde:
- $F$ = matriz de transição de estado
- $H$ = matriz de observação
- $Q$ = covariância do ruído do processo
- $R$ = covariância do ruído da observação
- $K_k$ = ganho de Kalman

**Suavizador Rauch-Tung-Striebel (RTS):**

```math
J_k = P_{k|k} \, F^T \, P_{k+1|k}^{-1}
```

```math
\hat{x}_{k|N}^s = \hat{x}_{k|k} + J_k \left(\hat{x}_{k+1|N}^s - F \, \hat{x}_{k|k}\right)
```

---

### 11. Machine Learning

**Random Forest (média de B árvores):**

```math
\hat{y} = \frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x})
```

**Gradient Boosting (modelo aditivo em estágios):**

```math
F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \cdot h_m(\mathbf{x})
```

Onde $\eta$ é a taxa de aprendizado e $h_m$ é o modelo fraco no estágio $m$.

**Métricas de Avaliação:**

Nash-Sutcliffe Efficiency (NSE):

```math
NSE = 1 - \frac{\displaystyle\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\displaystyle\sum_{i=1}^{n}(y_i - \bar{y})^2}
```

Root Mean Square Error (RMSE):

```math
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}
```

Índice de Concordância de Willmott:

```math
d = 1 - \frac{\displaystyle\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\displaystyle\sum_{i=1}^{n}\left(|\hat{y}_i - \bar{y}| + |y_i - \bar{y}|\right)^2}
```

Heidke Skill Score (HSS) — previsão binária de chuva:

```math
HSS = \frac{2(TP \cdot TN - FP \cdot FN)}{(TP+FN)(FN+TN) + (TP+FP)(FP+TN)}
```

---

## Estrutura do Projeto

```
ModeloPrevisaoChuvaParana/
├── main.py                         # Pipeline principal
├── configuracao.py                 # Configuração global
├── utilitarios.py                  # Funções utilitárias
├── logger_sistema.py               # Sistema de logging
├── excecoes.py                     # Exceções personalizadas
├── banco_dados.py                  # Gerenciador de banco de dados
├── coletor_inmet.py                # Coleta dados INMET
├── coletor_nasa.py                 # Coleta dados NASA POWER
├── coletor_elevacao.py             # Coleta dados de elevação
├── municipios_parana.py            # Dados dos 399 municípios
├── processador_dados.py            # Processamento de dados
├── interpolador_espacial.py        # Interpolação IDW/Kriging/RBF
├── gerador_features.py             # Engenharia de features
├── validador_dados.py              # Validação de dados
├── equacoes_navier_stokes.py       # Equações de Navier-Stokes
├── equacao_continuidade.py         # Equação da continuidade
├── termodinamica_atmosferica.py    # Clausius-Clapeyron, CAPE/CIN
├── dinamica_umidade.py             # Transporte de umidade
├── modelo_conveccao.py             # Convecção profunda
├── solver_numerico.py              # RK4, Crank-Nicolson, CFL
├── camada_limite.py                # Camada limite planetária
├── radiacao_solar.py               # Balanço de radiação
├── analise_series_temporais.py     # ARIMA, SARIMA
├── estatistica_bayesiana.py        # MCMC, Metropolis-Hastings
├── distribuicoes_extremos.py       # GEV, GPD
├── copulas_dependencia.py          # Cópulas espaciais
├── analise_wavelets.py             # CWT, DWT
├── regressao_espacial.py           # GWR, Moran's I
├── processos_estocasticos.py       # Markov, Poisson
├── teste_hipoteses.py              # Mann-Kendall, KS, ANOVA
├── modelo_random_forest.py         # Random Forest, Gradient Boosting
├── modelo_rede_neural.py           # MLP
├── modelo_lstm.py                  # LSTM (séries temporais)
├── modelo_xgboost.py               # XGBoost, LightGBM
├── modelo_ensemble.py              # Stacking, Blending
├── filtro_kalman.py                # Filtro de Kalman, EKF
├── avaliador_modelos.py            # Métricas (RMSE, NSE, POD)
├── analise_pca.py                  # PCA
├── analise_clusters.py             # K-Means
├── gerador_graficos_base.py        # Base de gráficos
├── graficos_espaciais.py           # Gráficos 1-5 (mapas)
├── graficos_temporais.py           # Gráficos 6-10 (séries)
├── graficos_estatisticos.py        # Gráficos 11-15 (estatística)
├── graficos_modelos.py             # Gráficos 16-20 (modelos)
├── modelo_numerico_integrado.py    # Integração numérica
├── modelo_estatistico_integrado.py # Integração estatística
├── modelo_ml_integrado.py          # Integração ML
├── gerador_relatorios.py           # Relatórios HTML
├── pipeline_coleta.py              # Pipeline de coleta
├── pipeline_previsao.py            # Pipeline de previsão
├── requirements.txt                # Dependências
└── README.md                       # Este arquivo
```

## 20 Gráficos Gerados

| # | Gráfico | Descrição |
|---|---------|-----------|
| 1 | Mapa de Precipitação Média | Distribuição espacial da chuva média anual |
| 2 | Mapa de Anomalias | Desvios da precipitação em relação à média |
| 3 | Campo de Vento | Vetores de vento com magnitude |
| 4 | Mapa de Temperatura | Distribuição espacial da temperatura |
| 5 | Mapa Topográfico | Elevação do terreno paranaense |
| 6 | Série Temporal | Precipitação diária com média móvel |
| 7 | Decomposição STL | Tendência + Sazonalidade + Resíduo |
| 8 | Ciclo Anual | Boxplot de precipitação por mês |
| 9 | Climatologia | Média mensal com intervalos de confiança |
| 10 | ACF/PACF | Autocorrelação e autocorrelação parcial |
| 11 | Distribuição | Histograma com distribuição Gamma ajustada |
| 12 | Q-Q Plot | Quantis observados vs teóricos |
| 13 | Valores Extremos | Períodos de retorno (GEV) |
| 14 | Posterior Bayesiano | Distribuições posteriori + trace plots |
| 15 | Escalograma Wavelet | Espectro de potência tempo-frequência |
| 16 | Comparação de Modelos | Radar chart de métricas |
| 17 | Previsão vs Observação | Série temporal comparativa |
| 18 | Scatter Obs vs Prev | Dispersão com linha 1:1 |
| 19 | Importância de Features | Top 20 variáveis mais relevantes |
| 20 | Previsão por Município | Previsões para principais cidades |

## Instalação e Execução

```bash
# Instalar dependências
pip install -r requirements.txt

# Executar o modelo
python main.py
```

## Fontes de Dados

- **INMET** (Instituto Nacional de Meteorologia): Dados de estações meteorológicas automáticas e convencionais
- **NASA POWER**: Dados de reanálise global (precipitação, radiação, temperatura)
- **Open-Elevation API**: Dados de altitude do terreno (SRTM)

## Tecnologias

- **Python 3.8+**
- **NumPy, SciPy**: Computação científica e equações diferenciais
- **Pandas**: Manipulação de dados
- **Scikit-learn**: Machine Learning
- **Statsmodels**: Modelos estatísticos (ARIMA, SARIMA)
- **Matplotlib**: Visualizações
- **XGBoost, LightGBM**: Gradient Boosting avançado
- **PyWavelets**: Análise wavelet

---

*Modelo desenvolvido por Luiz Tiago Wilcke para previsão meteorológica no Estado do Paraná, Brasil.*
