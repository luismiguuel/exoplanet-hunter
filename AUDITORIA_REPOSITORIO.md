# Auditoria Técnica do Repositório — ExoplanetHunter (CIN0144 — 2026.1)

Este documento consolida a auditoria científica e de engenharia de Machine Learning do repositório local **`exoplanet-hunter`**, comparando o estado original das Entregas 1 e 2 com o estado final pós-intervenção, mapeando 100% dos requisitos da disciplina **CIN0144 — Aprendizado de Máquina e Ciência de Dados (2026.1)** e verificando o atendimento ponto a ponto a todos os feedbacks da professora.

---

## 1. Inventário Completo do Repositório

### 1.1 Artefatos Originais Preservados (Integridade Histórica das Entregas 1 e 2)
Nenhum arquivo original das Entregas 1 e 2 foi modificado (`git diff` limpo sobre todos os arquivos rastreados previamente):

| Categoria | Arquivo | Função / Status |
|---|---|---|
| **Dados** | `data/cumulative.csv` | Snapshot congelado NASA Exoplanet Archive (`SELECT * FROM cumulative`, 30/09/2026), 9.564 × 153, SHA-256 `a85348f20082d24fb14d4a05a9a44c644b801998fad7cec36f8980eb1f0a69ab` |
| **Notebooks E1/E2** | `notebooks/01_eda.ipynb` | Entrega 1 — Análise Exploratória (38 células; 12 atributos físicos; integridade CRLF SHA-256 `9472d322...4fabbb22` preservada) |
| | `notebooks/02_preprocessing.ipynb` | Entrega 2 — Pré-processamento (36 células; 24 combinações em kNN `k=7`, 5-fold `StratifiedGroupKFold`) |
| **Código E2** | `src/pipelines.py` | Grade de 24 pipelines da Entrega 2 sobre `F12` |
| | `src/experiments.py` | Runner 5-fold e agregador da Entrega 2 |
| **Resultados E2** | `results/preprocessing_*.{csv,json}` (7 arquivos) | Resultados tabulares e metadados originais da Entrega 2 |
| **Ambiente E1/E2** | `requirements.txt`, `README.md` | Ambiente original Windows / Python `3.11.9`, `scikit-learn==1.9.1`, `pandas==2.2.3`, `numpy==2.1.3` |

### 1.2 Novos Artefatos da Entrega Final (Módulos, Notebook, Resultados, Figuras e Documentos)

| Categoria | Artefato | Conteúdo / Finalidade |
|---|---|---|
| **Código-fonte Final** | `src/final_config.py` | Taxonomia disjunta exata das 153 colunas (validada por `assert`), definições de `F12` e `F42`, carregamento com verificação SHA-256 e gerador determinístico de 10 folds `StratifiedGroupKFold` por `kepid` |
| | `src/final_eda.py` | Auditoria descritiva completa (`F12` e `F42` com Q1/Mediana/Q3/assimetria/AUC), esquema 10-fold e geração de `fig01`–`fig03` |
| | `src/final_preprocessing.py` | 4 estudos em 10-fold CV (2A Imputação/MNAR, 2B Varredura de `k` atributos, 2C Grade ampliada e interações × 6 famílias + OneHot + Oversampling, 2D Sensibilidade `k` vizinhos em kNN e KNNImputer) e geração de `fig04`–`fig07` |
| | `src/final_modeling.py` | Benchmark 10×3 Nested `StratifiedGroupKFold` para os 9 modelos dos 6 grupos em `F12` e `F42`, medição separada de tempos single-thread, matrizes de confusão, curvas ROC, *Permutation Importance* e geração de `fig08`–`fig11` |
| | `src/build_final_notebook.py` | Construtor e executor reprodutível de `notebooks/03_final_experiments.ipynb` |
| **Notebook Final** | `notebooks/03_final_experiments.ipynb` | Notebook executável com todas as tabelas, verificações de integridade e 11 figuras renderizadas |
| **Resultados Tabulares** | `results/final_metadata.json` | Versões exatas do ambiente, hash SHA-256, seeds, listas `F12`/`F42` e esquema CV |
| | `results/final_eda_taxonomy_153.csv`, `final_eda_taxonomy_summary.csv`, `final_eda_descriptive_f12.csv`, `final_eda_descriptive_f42.csv`, `final_fold_scheme_10fold.csv` | Tabelas completas da auditoria EDA e 10 folds agrupados por `kepid` |
| | `results/final_prep_imputation_{folds,summary}.csv`, `final_prep_selection_k_{folds,summary}.csv`, `final_prep_scale_reduction_grid.csv`, `final_prep_family_interactions.csv`, `final_prep_knn_sensitivity.csv`, `final_prep_knnimputer_sensitivity.csv` | Tabelas completas dos 4 estudos de pré-processamento e interações |
| | `results/final_models_search_spaces.csv`, `final_models_folds.csv`, `final_models_summary.csv`, `final_models_f42_vs_f12.csv`, `final_models_roc_curves.csv`, `final_models_permutation_importance_{folds,summary}.csv` | Tabelas completas do benchmark 10-fold Nested CV (180 execuções externas = 9 modelos × 2 conjuntos × 10 folds) |
| **Figuras (200 DPI)** | `results/figures/fig01_eda_distributions_f12.png` a `fig11_models_interpretability.png` | 11 figuras autossuficientes, inspecionadas visualmente quanto à legibilidade e ausência de sobreposições |
| **Ambiente Final** | `requirements_final.txt` | Freeze completo do ambiente `.venv` executado |
| **Documentação Final** | `AUDITORIA_REPOSITORIO.md`, `RELATORIO_FINAL_CIN0144.md` | Auditoria técnica e relatório final 100% autossuficiente |

---

## 2. Ambiente Computacional Exato

| Componente | Ambiente Original (Entregas 1 e 2) | Ambiente da Entrega Final (`.venv`) |
|---|---|---|
| **Sistema Operacional** | Windows | `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43` |
| **Python** | `3.11.9` | `3.14.4` |
| **scikit-learn** | `1.9.1` | `1.9.1` |
| **numpy** | `2.1.3` | `2.5.5` |
| **pandas** | `2.2.3` | `3.1.2` |
| **scipy** | `1.17.1` | `1.18.1` |
| **matplotlib** | `3.9.2` | `3.11.2` |
| **seaborn** | `0.13.2` | `0.13.2` |
| **joblib / threadpoolctl** | `1.6.0` / `3.7.0` | `1.6.0` / `3.8.0` |
| **ipykernel / nbformat / nbclient** | `6.29.5` / `5.11.1` / `0.11.0` | `7.4.0` / `5.11.1` / `0.11.0` |
| **Hardware de execução** | Não registrado | 16 vCPUs (tuning paralelo `n_jobs=12`; tempos de treino/inferência isolados com `threadpool_limits(1)` e `n_jobs=1`) |

---

## 3. Auditoria de Data Leakage (3 Níveis)

| Nível de Leakage | Diagnóstico & Controle Implementado | Evidência Verificável |
|---|---|---|
| **1. Target / Catalog Leakage** | **Eliminado (0 colunas vazadoras em `F12` e `F42`).** Excluídas rigorosamente as 12 colunas de alvo/vetting (`koi_disposition`, `koi_pdisposition` [99,90% de concordância com o alvo], `koi_score` [AUC 0,9711], `kepler_name`, 4 flags `koi_fpflag_*` [98,79% de concordância com FP], `koi_comment` e 3 constantes de vetting), além de `koi_count` (multiplicidade dependente do catálogo final), `koi_bin_oedp_sig` (estatística do módulo Robovetter espelhando os 1.510 NaNs de `koi_score`) e épocas/coordenadas celestes absolutas (`koi_time0`, `koi_time0bk`, `koi_fwm_sra`, `koi_fwm_sdec`). | `src/final_config.py` (`TAXONOMY_GROUPS` com `assert` exato das 153 colunas); `results/final_eda_taxonomy_153.csv` |
| **2. Group Leakage (`kepid`)** | **Eliminado (`shared_stars == 0` em todos os 10 folds externos e 3 folds internos).** Das 8.214 estrelas distintas, 938 possuem múltiplos KOIs (2.288 objetos = 23,9% da base; até 7 KOIs/estrela; 110 estrelas misturam classes 0 e 1). Todos os splits externos e internos usam `StratifiedGroupKFold` agrupado por `kepid`. | `results/final_fold_scheme_10fold.csv`; `assert` em `make_10fold_splits()` (`src/final_config.py`) |
| **3. Pipeline & Tuning Leakage** | **Eliminado.** Todo `SimpleImputer`, `PowerTransformer`, `RobustScaler`, `StandardScaler`, `MinMaxScaler`, `QuantileTransformer`, `KNNImputer`, `IterativeImputer`, `PCA`, `LDA`, `SelectKBest`, `OneHotEncoder` e `Oversampling` recebe `fit` exclusivamente nos índices de treino de cada fold. A escolha de hiperparâmetros ocorre exclusivamente nos 3 folds internos de cada fold externo (Nested CV 10×3), sem tocar os dados de teste externo. | `src/final_preprocessing.py` e `src/final_modeling.py` (`_precompute_inner_fold` + refit limpo por fold externo) |

---

## 4. Matriz de Conformidade CIN0144 (Antes × Depois)

| Requisito Oficial CIN0144 (2026.1) | Estado Inicial (Pós-E2) | Estado Final | Evidência no Repositório |
|---|---|---|---|
| Base > 10 atributos e > 1.000 instâncias | OK (9.564 × 12) | **OK (9.564 × 42 e 9.564 × 12)** | `data/cumulative.csv`, `src/final_config.py` |
| EDA completa (distribuições, padrões, ausentes, outliers, redundâncias) | PARCIAL (12 cols sem critério; relatório incompleto) | **OK** | `results/final_eda_*.csv`, `fig01`–`fig03`, `RELATORIO_FINAL_CIN0144.md` §3.1 |
| Pré-processamento justificado (imputação, escala, seleção, redução, balanceamento) | PARCIAL (24 comb. em kNN fixo, 5 críticas E2) | **OK** | `src/final_preprocessing.py`, `results/final_prep_*.csv`, `fig04`–`fig07`, §4.1 |
| Protocolo 10-fold CV + seeds fixas | FALTANDO (5-fold na E2) | **OK (10-fold Nested CV `kepid`, `SEED=42`)** | `results/final_fold_scheme_10fold.csv`, `src/final_modeling.py` |
| Ajuste de hiperparâmetros com justificativa de faixas e valores | FALTANDO | **OK (Nested CV 10×3, 9 grades justificadas)** | `results/final_models_search_spaces.csv`, `final_models_summary.csv` |
| Grupo 1: **kNN** (`KNeighborsClassifier`) | PARCIAL (`k=7` fixo, 5 folds) | **OK (tunado em F12 e F42)** | `results/final_models_summary.csv` (F42 AUC `0,9520 ± 0,0042`) |
| Grupo 2: **Árvore de Decisão** (`DecisionTreeClassifier`) | FALTANDO | **OK (tunado em F12 e F42)** | `results/final_models_summary.csv` (F42 AUC `0,9387 ± 0,0083`) |
| Grupo 3: **Regressão Logística** (`LogisticRegression`) | FALTANDO | **OK (tunado em F12 e F42)** | `results/final_models_summary.csv` (F42 AUC `0,9424 ± 0,0070`) |
| Grupo 4: **MLP** (`MLPClassifier`) | FALTANDO | **OK (tunado em F12 e F42)** | `results/final_models_summary.csv` (F42 AUC `0,9620 ± 0,0049`) |
| Grupo 5a: **Ensemble — Random Forest** | FALTANDO | **OK (tunado em F12 e F42)** | `results/final_models_summary.csv` (F42 AUC `0,9647 ± 0,0021`) |
| Grupo 5b: **Ensemble — Bagging** | FALTANDO | **OK (tunado em F12 e F42)** | `results/final_models_summary.csv` (F42 AUC `0,9618 ± 0,0024`) |
| Grupo 5c: **Ensemble — Boosting** (`HistGradientBoosting` + `GradientBoosting`) | FALTANDO | **OK (2 variantes tunadas em F12 e F42)** | `results/final_models_summary.csv` (F42 AUC `0,9673 ± 0,0020` e `0,9648 ± 0,0026`) |
| Grupo 6: **Naive Bayes** (`GaussianNB`) | FALTANDO | **OK (tunado em F12 e F42)** | `results/final_models_summary.csv` (F42 AUC `0,8968 ± 0,0119`) |
| Métricas obrigatórias: AUC, F1, Acurácia (Média ± DP) + Matriz de Confusão Média | FALTANDO | **OK (+ Precisão, Recall, PR-AUC, tempos treino/inferência)** | `results/final_models_summary.csv`, `fig08`–`fig10` |
| Discussão nos 4 eixos (Desempenho, Robustez, Interpretabilidade, Custo) | FALTANDO | **OK (+ Permutation Importance em 10 folds)** | `fig10`, `fig11`, `RELATORIO_FINAL_CIN0144.md` §4.3 |

---

## 5. Checklist de Atendimento às Críticas da Professora (Entregas 1 e 2)

| Crítica Específica da Professora | Como Foi Sanada na Entrega Final | Evidência Verificável |
|---|---|---|
| **E1-1:** *"Dos 153 atributos da base, a exploração detalhada cobre 12, escolhidos sem critério declarado"* | Taxonomia disjunta completa das 153 colunas (soma exata = 153) + definição objetiva de `F42` (42 atributos físicos livres de leakage) + comparação empírica pareada `F42` vs `F12` comprovando ganho de `+3,99` a `+11,92 p.p.` em AUC em todos os 9 modelos. | `final_eda_taxonomy_153.csv`, `final_eda_descriptive_f42.csv`, `fig02`, `final_models_f42_vs_f12.csv`, Relatório §3.1 e §4.2 |
| **E1-2:** *"Relatório remete ao notebook; só 2 de 12 hist/boxplots exibidos; quartis citados mas fora da tabela; 3ª dispersão omitida"* | **Zero remissões a notebooks** no relatório final. Todas as tabelas descritivas (`F12` e os 30 adicionais de `F42`) trazem explicitamente **Q1, Mediana e Q3**; `fig01` exibe todos os 12 histogramas+boxplots; `fig02` exibe **todas as 3 dispersões**, incluindo `koi_srad × koi_slogg`. | `fig01_eda_distributions_f12.png`, `fig02_eda_correlations_and_scatters.png`, Relatório §3.1 |
| **E2-1:** *"A comparação entre as duas imputações se encerra em empate sem investigar por quê"* | Exp 2A demonstrou as **duas causas reais**: (i) diluição em `F12` (apenas 3,81% das linhas e 2,81% das células têm NaN); (ii) mecanismo MNAR nas 363 linhas `koi_fittype='none'` (70,8% FP), onde a média sob `RobustScaler` isola os ausentes a `16,5` IQRs da mediana (vs `5,2` IQRs da mediana pura), elevando a acurácia no subconjunto com NaN de `61,35%` para `66,11%` (e `66,26%` com `MissingIndicator` explícito). Em `F42` (~23% linhas com NaN), o empate desaparece e `median + MissingIndicator + YeoJohnson` domina kNN e LogReg, enquanto `KNNImputer` piora o desempenho ao apagar o sinal MNAR. | `final_prep_imputation_summary.csv`, `fig03`, `fig04`, Relatório §4.1.1 |
| **E2-2:** *"O número de atributos mantidos na seleção foi fixado sem justificativa"* | Exp 2B varreu `k ∈ {2,4,6,8,10,12}` em `F12` e `k ∈ {4,8,12,16,20,25,30,36,42}` em `F42` sob 4 seletores (`f_classif` bruto, `f_classif` pós-Yeo-Johnson, `mutual_info`, importância RF), provando que `f_classif` bruto falhou ao descartar `koi_prad`/`koi_insol`/`koi_period`, que `k=12` domina em `F12`, e que em `F42` o ponto ótimo varia por família (`k=20` em kNN vs `k=36..42` em RF/LogReg). | `final_prep_selection_k_summary.csv`, `fig05`, Relatório §4.1.2 |
| **E2-3:** *"Não houve esforço em ampliar o espaço de combinações"* | Espaço ampliado para: 9 pipelines de imputação (`mean`, `median`, `MissingIndicator`, `KNNImputer`, `IterativeImputer`), 6 escaladores/transformadores (`none`, `MinMax`, `Standard`, `Robust`, `PowerTransformer(Yeo-Johnson)`, `QuantileTransformer`), 5 reduções (`none`, `PCA 90%`, `PCA 95%`, `LDA`, `SelectKBest(MI)`), `OneHotEncoder` de categóricas (`koi_fittype`, `koi_sparprov`), verificação empírica de balanceamento (`Oversample 50/50`) e avaliação cruzada sobre 6 famílias de modelos. | `final_prep_scale_reduction_grid.csv`, `final_prep_family_interactions.csv`, `fig06`, Relatório §4.1.3 |
| **E2-4:** *"Discussão curta das interações entre etapas"* | Análise mecanística completa de: `Robust × PCA(95%)` (colapso de variância em 2–5 componentes), `Yeo-Johnson × PCA(95%)`, `LDA` invariante a escala, `PCA × Árvores` (degradação por rotação dos eixos), e a descoberta crítica **`MissingIndicator × GaussianNB`** (`-0,1313` AUC por colinearidade dos indicadores binários, revertido em `+0,1477` por seleção MI ou remoção de indicadores). | `fig06`, Relatório §4.1.3 |
| **E2-5:** *"Definição do número de vizinhos ficou mal explicada"* | Exp 2D gerou curvas completas de viés-variância (treino vs validação em 10 folds) para `KNeighborsClassifier` (`k ∈ {1..51}`, `uniform` vs `distance`, Manhattan vs Euclidiana) e para `KNNImputer` (`n_neighbors ∈ {3..15}` pós-escalonamento), justificando `k` ímpar, fronteira ruidosa em `k=1..3`, suavização em `k=51` e o ajuste final via Nested CV (`k=21` modal em `F42`). | `final_prep_knn_sensitivity.csv`, `final_prep_knnimputer_sensitivity.csv`, `fig07`, Relatório §4.1.4 |

---

## 6. Comandos Exatos de Reprodução

A partir da raiz do repositório (`/home/sirmi/projects/exoplanet-hunter`):

```bash
# 1. Criar ambiente virtual e instalar dependências
python3 -m venv .venv
.venv/bin/pip install -r requirements_final.txt

# 2. Etapa 1 — Auditoria EDA (153 colunas, F12 vs F42, 10-fold scheme, fig01-fig03)
.venv/bin/python src/final_eda.py

# 3. Etapa 2 — Estudo ampliado de pré-processamento e interações (fig04-fig07)
.venv/bin/python src/final_preprocessing.py

# 4. Etapa 3 — Benchmark 10x3 Nested CV dos 9 modelos em F12 e F42 (fig08-fig11)
.venv/bin/python src/final_modeling.py

# 5. Etapa 3b — Gerar e executar o notebook consolidado com outputs
.venv/bin/python src/build_final_notebook.py --execute
```
