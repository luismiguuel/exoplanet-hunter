# ExoplanetHunter — Classificação de Objetos de Interesse da Missão Kepler

Projeto completo da disciplina **CIN0144 — Aprendizado de Máquina e Ciência de Dados (2026.1)** voltado à triagem supervisionada de objetos de interesse da missão espacial **Kepler** (NASA), distinguindo **falsos positivos** (`0 = FALSE POSITIVE`) de **candidatos/confirmados** (`1 = CANDIDATE` ou `CONFIRMED`).

> **Documentação principal:**
> - **Relatório Final (autossuficiente):** [RELATORIO_FINAL_CIN0144.md](RELATORIO_FINAL_CIN0144.md)
> - **Auditoria Técnica e Conformidade:** [AUDITORIA_REPOSITORIO.md](AUDITORIA_REPOSITORIO.md)
> - **Notebook Consolidado da Entrega Final:** [notebooks/03_final_experiments.ipynb](notebooks/03_final_experiments.ipynb)

---

## 1. Dados de Entrada

- **Arquivo congelado:** [data/cumulative.csv](data/cumulative.csv)
- **Origem:** [NASA Exoplanet Archive — tabela `cumulative`](https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+cumulative&format=csv) (DOI: `10.26133/NEA4`)
- **Consulta TAP:** `SELECT * FROM cumulative` | **Extração:** 30/09/2026
- **Dimensões:** **9.564 registros** (`kepoi_name` único, 0 duplicatas), **8.214 estrelas distintas** (`kepid`) e **153 colunas originais**
- **Distribuição do alvo (`koi_disposition`):** `FALSE POSITIVE` = 4.839 (50,60%), `CONFIRMED` = 2.748 (28,73%) e `CANDIDATE` = 1.977 (20,67%) → alvo binário **4.839 (50,60%) vs 4.725 (49,40%)**
- **SHA-256:** `a85348f20082d24fb14d4a05a9a44c644b801998fad7cec36f8980eb1f0a69ab`

> Todos os scripts e notebooks carregam exclusivamente a cópia local versionada com validação de integridade SHA-256. `CANDIDATE` representa 41,84% da classe positiva e não equivale a confirmação observacional de exoplaneta.

---

## 2. Estrutura do Repositório

```text
exoplanet-hunter/
├── data/
│   └── cumulative.csv                          # Snapshot congelado (9.564 × 153)
├── notebooks/
│   ├── 01_eda.ipynb                            # Entrega 1 — Análise Exploratória (preservado)
│   ├── 02_preprocessing.ipynb                  # Entrega 2 — Pré-processamento 24 comb. (preservado)
│   └── 03_final_experiments.ipynb              # Entrega Final — Experimento consolidado (executado)
├── src/
│   ├── pipelines.py                            # Pipelines originais da Entrega 2 (preservado)
│   ├── experiments.py                          # Runner 5-fold original da Entrega 2 (preservado)
│   ├── final_config.py                         # Taxonomia das 153 colunas, F12/F42 e splits 10-fold
│   ├── final_eda.py                            # Auditoria EDA completa e figuras fig01–fig03
│   ├── final_preprocessing.py                  # Estudos 2A–2D (imputação, k, interações) e fig04–fig07
│   ├── final_modeling.py                       # Benchmark 10×3 Nested CV (9 modelos, F12 vs F42) e fig08–fig11
│   └── build_final_notebook.py                 # Gerador/executor de notebooks/03_final_experiments.ipynb
├── results/
│   ├── preprocessing_*.{csv,json}              # Artefatos originais da Entrega 2 (7 arquivos, preservados)
│   ├── final_*.{csv,json}                      # Tabelas e metadados da Entrega Final
│   └── figures/
│       └── fig01_...png .. fig11_...png        # 11 figuras autossuficientes (200 DPI)
├── AUDITORIA_REPOSITORIO.md                    # Inventário, controle de leakage e checklist CIN0144
├── RELATORIO_FINAL_CIN0144.md                  # Relatório final completo e autossuficiente
├── requirements.txt                            # Dependências originais (Entregas 1 e 2)
└── requirements_final.txt                      # Dependências exatas da Entrega Final
```

---

## 3. Resumo dos Experimentos e Resultados da Entrega Final

### 3.1 Taxonomia das 153 Colunas e Recortes `F12` vs `F42`
A auditoria disjunta das 153 colunas removeu **12 colunas de alvo/leakage** (`koi_disposition`, `koi_pdisposition`, `koi_score`, `kepler_name`, flags `koi_fpflag_*`, `koi_comment` e 3 constantes de vetting), **19 identificadores/coordenadas/metadados**, **24 colunas 100% vazias**, **3 constantes físicas**, **47 incertezas `*_err*`** e **6 colunas excluídas por critério metodológico** (época/posição absoluta, `koi_count` e `koi_bin_oedp_sig`). Restam **42 atributos físicos/observacionais genuínos (`F42`)**, contendo os **12 atributos originais (`F12`)** como subconjunto estrito.

### 3.2 Protocolo Experimental (Zero Leakage em 3 Níveis)
- **Validação externa:** `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)` agrupado por `kepid` (**zero estrelas compartilhadas** entre treino e teste em todos os folds).
- **Ajuste de hiperparâmetros:** Nested CV **10 × 3** (3 folds internos agrupados por `kepid`, critério `roc_auc`), com todo pré-processamento ajustado exclusivamente no treino de cada fold.
- **Custo computacional:** tempos de treino e inferência medidos separadamente com `threadpool_limits(1)` e `n_jobs=1`.

### 3.3 Desempenho Comparativo (10-fold Nested CV — `F42` vs `F12`)

| Modelo | Grupo CIN0144 | AUC (`F12`) | AUC (`F42`) | ΔAUC | F1 (`F42`) | Acurácia (`F42`) | Treino / Inferência (`F42`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`HistGradientBoosting`** | Ensemble (Boosting) | 0,9244 ± 0,0060 | **0,9673 ± 0,0020** | +0,0429 | **0,8938 ± 0,0068** | **0,8955 ± 0,0068** | 2,78 s / 37 ms |
| `Gradient Boosting` | Ensemble (Boosting) | 0,9199 ± 0,0070 | 0,9648 ± 0,0026 | +0,0449 | 0,8923 ± 0,0084 | 0,8940 ± 0,0086 | 29,89 s / 20 ms |
| `Random Forest` | Ensemble (RF) | 0,9194 ± 0,0066 | 0,9647 ± 0,0021 | +0,0453 | 0,8884 ± 0,0058 | 0,8909 ± 0,0059 | 9,10 s / 58 ms |
| `MLP` | MLP | 0,9221 ± 0,0039 | 0,9620 ± 0,0049 | +0,0399 | 0,8880 ± 0,0081 | 0,8907 ± 0,0080 | 6,85 s / 25 ms |
| `Bagging` | Ensemble (Bagging) | 0,9176 ± 0,0057 | 0,9618 ± 0,0024 | +0,0442 | 0,8834 ± 0,0054 | 0,8859 ± 0,0055 | 36,80 s / 145 ms |
| `kNN` | kNN | 0,9092 ± 0,0048 | 0,9520 ± 0,0042 | +0,0428 | 0,8724 ± 0,0056 | 0,8689 ± 0,0057 | 1,91 s / 542 ms |
| `Logistic Regression` | Regressão Logística | 0,8232 ± 0,0173 | 0,9424 ± 0,0070 | **+0,1192** | 0,8743 ± 0,0080 | 0,8754 ± 0,0082 | 2,81 s / 13 ms |
| `Decision Tree` | Árvore de Decisão | 0,8861 ± 0,0074 | 0,9387 ± 0,0083 | +0,0526 | 0,8677 ± 0,0102 | 0,8698 ± 0,0097 | 0,32 s / 3,6 ms |
| `Gaussian Naive Bayes` | Naive Bayes | 0,8090 ± 0,0148 | 0,8968 ± 0,0119 | +0,0877 | 0,8267 ± 0,0073 | 0,8003 ± 0,0094 | 2,75 s / 32 ms |

**Principais achados de pré-processamento:**
- **Imputação e MNAR:** o empate global `mean` vs `median` em `F12` deve-se à diluição (3,81% de linhas com `NaN`) combinada a um efeito MNAR nas 363 linhas com `koi_fittype='none'` (70,8% `FALSE POSITIVE`), onde `mean` sob `RobustScaler` isolava os ausentes atuando como indicador implícito; em `F42` (~23% de linhas com `NaN`), `SimpleImputer(median, add_indicator=True) + PowerTransformer(yeo-johnson)` supera mediana pura e `KNNImputer` em `kNN` e `Logistic Regression`.
- **Interações entre etapas e modelos:** `RobustScaler + PCA(95%)` colapsa para 2–5 componentes devido a extremos não comprimidos (resolvido por `Yeo-Johnson`), `PCA` degrada árvores por rotacionar eixos físicos, e `MissingIndicator` degrada `GaussianNB` (`0,8765 → 0,7452`) por colinearidade entre indicadores binários — razão pela qual o `GaussianNB` opera com `Yeo-Johnson` sem `MissingIndicator` (`0,8968`).
- **Balanceamento e encoding:** *random oversampling* 50/50 teve efeito nulo (confirmando a razão natural 50,6% / 49,4%) e `OneHotEncoder(koi_fittype, koi_sparprov)` trouxe efeito marginal.

---

## 4. Ambiente e Reprodução

### Entrega Final (Linux / WSL2 — Python 3.14.4, `scikit-learn 1.9.1`)
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements_final.txt

# 1. Auditoria EDA, taxonomia das 153 colunas, 10-fold scheme e fig01–fig03
.venv/bin/python src/final_eda.py

# 2. Estudo ampliado de pré-processamento e interações (Exps 2A–2D) e fig04–fig07
.venv/bin/python src/final_preprocessing.py

# 3. Benchmark 10×3 Nested CV dos 9 modelos em F12 e F42 e fig08–fig11
.venv/bin/python src/final_modeling.py

# 4. Construir e executar o notebook consolidado (carrega artefatos já gerados)
.venv/bin/python src/build_final_notebook.py --execute
```

### Entregas Anteriores (Preservadas)
Os notebooks [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) (Entrega 1) e [notebooks/02_preprocessing.ipynb](notebooks/02_preprocessing.ipynb) (Entrega 2 — 24 combinações com kNN fixo `k=7` em 5 folds), seus módulos [src/pipelines.py](src/pipelines.py) e [src/experiments.py](src/experiments.py), o arquivo de dependências original [requirements.txt](requirements.txt) (Python 3.11.9) e os 7 arquivos `results/preprocessing_*.{csv,json}` foram mantidos integralmente intactos para rastreabilidade histórica.
