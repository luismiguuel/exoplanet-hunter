# ExoplanetHunter — Classificação de Objetos de Interesse da Missão Kepler
**Relatório Final do Projeto — CIN0144: Aprendizado de Máquina e Ciência de Dados (2026.1)**

---

## 1. Introdução

A detecção de exoplanetas pelo método de trânsito consiste em identificar quedas periódicas no brilho observado de uma estrela hospedeira quando um objeto cruza sua linha de visada. Na missão espacial **Kepler** (NASA), sinais periódicos detectados (*Threshold Crossing Events* — TCEs) são catalogados como **Kepler Objects of Interest (KOIs)**, mas uma parcela expressiva desses sinais origina-se de **falsos positivos astrofísicos ou instrumentais** — sobretudo estrelas binárias eclipsantes de fundo, binárias eclipsantes rasantes e artefatos fotométricos. Como a confirmação observacional por espectroscopia de velocidade radial ou imagem de alta resolução exige tempo escasso de grandes telescópios terrestres, modelos automáticos de triagem sobre parâmetros tabulares do trânsito e da estrela desempenham papel prático direto na priorização de candidatos.

O projeto **ExoplanetHunter** formula essa triagem como uma tarefa de **classificação binária supervisionada** sobre a tabela cumulativa de KOIs do NASA Exoplanet Archive (`cumulative`), mapeando `koi_disposition` em:
- **Classe 0 (`FALSE POSITIVE`):** 4.839 objetos (50,60%).
- **Classe 1 (`CANDIDATE` ou `CONFIRMED`):** 4.725 objetos (49,40%), compostos por 2.748 confirmados (28,73% do total) e 1.977 candidatos (20,67% do total).

> **Ressalva interpretativa:** `CANDIDATE` representa 41,84% da classe positiva e não equivale a um exoplaneta confirmado; previsões positivas devem ser lidas como priorização para investigação complementar, e não como descoberta física.

Em atendimento às diretrizes da entrega final e aos feedbacks recebidos nas Entregas 1 e 2, este relatório é **integralmente autossuficiente** (todas as tabelas, quartis e figuras citadas constam no próprio documento) e concentra sua profundidade nos **experimentos conduzidos**, na **análise causal e de interações do pré-processamento**, na **comparação sistemática dos 6 grupos de algoritmos obrigatórios em validação cruzada 10-fold aninhada** e na **discussão crítica sob desempenho, robustez, interpretabilidade e custo computacional**.

---

## 2. Conceitos Básicos

### 2.1 Famílias de Algoritmos Avaliados
Para cobrir integralmente os seis grupos de classificação exigidos na disciplina (implementados em `scikit-learn`), avaliamos nove estimadores com vieses indutivos complementares:

1. **k-Nearest Neighbors (`KNeighborsClassifier`):** classificador não paramétrico baseado em instâncias (*lazy learner*). Classifica cada objeto pela votação (uniforme ou ponderada pelo inverso da distância) dos $k$ vizinhos mais próximos segundo a distância de Minkowski ($p=1$ Manhattan ou $p=2$ Euclidiana). É altamente sensível à escala das variáveis, a caudas extremas e à maldição da dimensionalidade, com custo computacional concentrado na inferência.
2. **Árvore de Decisão (`DecisionTreeClassifier`):** particiona recursivamente o espaço de atributos por cortes ortogonais aos eixos maximizando a pureza (impureza de Gini ou Entropia). É invariante a transformações monotônicas de escala e altamente interpretável, porém apresenta alta variância quando profunda sem regularização.
3. **Regressão Logística (`LogisticRegression`):** modelo linear probabilístico que estima $P(y=1\mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b)$ sob regularização $L_2$ ou esparsa $L_1$ controlada pelo inverso da penalidade $C$. Requer variáveis em escala comparável e beneficia-se de linearização de caudas assimétricas.
4. **Multilayer Perceptron (`MLPClassifier`):** rede neural *feedforward* totalmente conectada com camadas ocultas não lineares (ativação ReLU), treinada por gradiente estocástico (Adam) com regularização $L_2$ ($\alpha$) e *early stopping*. Capta interações não lineares complexas, mas depende fortemente de normalização e ajuste de capacidade.
5. **Ensembles de Árvores (3 subtipos):**
   - **Bagging (`BaggingClassifier`):** combina múltiplas árvores treinadas em amostras *bootstrap* do treino, reduzindo variância por média de previsões, porém usando 100% dos atributos em cada divisão (gerando árvores correlacionadas).
   - **Random Forest (`RandomForestClassifier`):** estende o Bagging ao subamostrar um subconjunto aleatório de atributos (`max_features`) em cada nó, descorrelacionando as árvores e reduzindo ainda mais a variância.
   - **Boosting (`GradientBoostingClassifier` e `HistGradientBoostingClassifier`):** constrói árvores rasas sequencialmente, onde cada estágio corrige os erros residuais (gradientes negativos da *log-loss*) do conjunto anterior, reduzindo primariamente o viés. A variante baseada em histogramas (`HistGradientBoosting`, inspirada no LightGBM) discretiza variáveis contínuas em até 255 *bins*, obtendo aceleração expressiva e regularização $L_2$ nativa nas folhas.
6. **Naive Bayes Gaussiano (`GaussianNB`):** classificador generativo baseado no Teorema de Bayes sob a hipótese de independência condicional entre atributos dada a classe e distribuição normal univariada por atributo. É extremamente rápido, mas degrada-se sob assimetria severa ou forte colinearidade entre atributos.

### 2.2 Técnicas de Pré-processamento Investigadas
- **Imputação e sinalização de ausência:** `SimpleImputer` (média e mediana), `MissingIndicator` (`add_indicator=True`, adicionando variáveis binárias que preservam o padrão MNAR/MAR de ausência), `KNNImputer` (imputação local por vizinhos, obrigatoriamente aplicada *após* escalonamento) e `IterativeImputer` (imputação multivariada iterativa via regressão Ridge).
- **Escalonamento e tratamento de assimetria:** `StandardScaler` (média/DP), `MinMaxScaler` ($[0,1]$), `RobustScaler` (mediana/IQR), `PowerTransformer(method='yeo-johnson')` (transformação paramétrica que reduz assimetria extrema em valores positivos, nulos ou negativos e padroniza média 0 / DP 1) e `QuantileTransformer(output_distribution='normal')`.
- **Seleção de atributos e redução de dimensionalidade:** filtros univariados `SelectKBest` com ANOVA $F$ (`f_classif`) e Informação Mútua (`mutual_info_classif`), seleção embarcada por importância de `RandomForest`, `PCA` (retenção de 90% e 95% da variância) e `LDA` (projeção discriminante linear 1D em classificação binária).
- **Codificação categórica e balanceamento:** `OneHotEncoder` (para variáveis nominais de procedência `koi_fittype` e `koi_sparprov`) e verificação empírica de *random oversampling* 50/50 exclusivamente no treino.

---

## 3. Experimentos

### 3.1 Base de Dados, Taxonomia Completa dos 153 Atributos e EDA Autossuficiente

Os dados correspondem ao snapshot congelado da tabela **KOI Cumulative** do NASA Exoplanet Archive (consulta TAP `SELECT * FROM cumulative`, extraída em 30/09/2026, DOI `10.26133/NEA4`, arquivo `data/cumulative.csv`, SHA-256 `a85348f20082d24fb14d4a05a9a44c644b801998fad7cec36f8980eb1f0a69ab`), com **9.564 objetos distintos** (`kepoi_name` único, zero linhas duplicadas) associados a **8.214 estrelas hospedeiras distintas** (`kepid`) e **153 colunas originais**.

#### Taxonomia Disjunta das 153 Colunas e Critério Explícito de Recorte (`F12` vs `F42`)
Na Entrega 1, a exploração detalhada havia sido limitada a 12 atributos (`F12`) sem justificativa formal sobre os outros 141. Para sanar integralmente essa lacuna, todas as **153 colunas** foram auditadas e particionadas em sete grupos mutuamente exclusivos (soma exata = 153):

| Grupo Taxonômico (Disjunto) | Colunas | 100% Vazias | Constantes | % NaN Médio | Destino e Justificativa Técnica |
|---|---:|---:|---:|---:|---|
| **1. Alvo e Target/Catalog Leakage** | 12 | 0 | 3 | 8,31% | **Excluídas:** `koi_disposition` (alvo), `koi_pdisposition` (concorda com o alvo binário em **99,90%** — 9.554/9.564), `koi_score` (**AUC univariada = 0,9711**), `kepler_name` (presente em 2.746/2.748 confirmados e 2/4.839 FP), 4 flags `koi_fpflag_nt/ss/co/ec` (qualquer flag > 0 concorda em **98,79%** com FP; `koi_fpflag_nt` ainda possui anomalia `465`), `koi_comment` e 3 constantes de vetting (`koi_vet_stat`, `koi_vet_date`, `koi_disp_prov`). |
| **2. Identificadores, Coordenadas e Metadados** | 19 | 0 | 5 | 1,99% | **Excluídas como preditores:** `kepid` (usado como chave de grupo na CV), `kepoi_name`, `ra`/`dec`/`ra_str`/`dec_str`, `ra_err`/`dec_err` (constantes=0), `koi_delivname`/`koi_limbdark_mod`/`koi_trans_mod` (constantes), `koi_quarters`, `koi_tce_plnt_num`, `koi_tce_delivname`, `koi_datalink_dvs/dvr`, `koi_parm_prov`, `koi_fittype` e `koi_sparprov` *(as duas últimas testadas via One-Hot no Exp 2C)*. |
| **3. Estrutural: 100% Vazias (NaN)** | 24 | 24 | 0 | 100,00% | **Excluídas:** 19 colunas de erro completamente vazias + 5 físicas sem nenhum valor (`koi_model_dof`, `koi_model_chisq`, `koi_longp`, `koi_ingress`, `koi_sage`). |
| **4. Estrutural: Constantes Físicas** | 3 | 0 | 3 | 3,80% | **Excluídas (variância zero):** `koi_eccen` (=0), `koi_ldm_coeff3` (=0) e `koi_ldm_coeff4` (=0), perfazendo 11 constantes no total com os Grupos 1 e 2. |
| **5. Incertezas / Erros de Medição (`*_err*`)** | 47 | 0 | 0 | 4,69% | **Excluídas:** incertezas assimétricas (`*_err1`, `*_err2`) e simétricas (`*_err`) das estimativas *(total geral de `*_err*` na base = 68: 19 vazias + 2 constantes + 47 populadas)*; refletem precisão do ajuste e introduzem forte colinearidade com a magnitude do sinal. |
| **6. Excluídas por Critério Metodológico** | 6 | 0 | 0 | 4,40% | **Excluídas preventivamente:** 4 de época/posição celeste absoluta sem física intrínseca do trânsito (`koi_time0`, `koi_time0bk` [redundância exata $+2.454.833$], `koi_fwm_sra`, `koi_fwm_sdec`); `koi_count` (multiplicidade no catálogo cumulativo final, indisponível para um sinal inédito isolado); e `koi_bin_oedp_sig` (estatística do módulo Robovetter com padrão exato de 1.510 ausências espelhando `koi_score`). |
| **7. Atributos Físicos Retidos (`F42`)** | **42** | 0 | 0 | 4,47% | **Retidos por critério explícito:** 100% das grandezas físicas/observacionais válidas e livres de leakage, organizadas em 4 blocos — **Trânsito e Órbita (10)**, **Objeto e Sinal TCE (7)**, **Estrela e Fotometria Multibanda (14)** e **Diagnósticos de Centróide (11)**. Contém **`F12` (12 atributos)** como subconjunto estrito. |
| **Total Auditado** | **153** | **24** | **11** | — | **12 + 19 + 24 + 3 + 47 + 6 + 42 = 153 (cobertura integral).** |

Para unir **continuidade experimental com as Entregas 1–2** e **rigor metodológico na Entrega Final**, todos os experimentos comparam diretamente o recorte original **`F12`** (12 atributos físicos) contra o conjunto físico ampliado e justificado **`F42`** (42 atributos).

#### Estatísticas Descritivas Completas (com Q1, Mediana, Q3, Assimetria e Poder Discriminativo)
A Tabela abaixo apresenta o resumo completo de **`F12`** (incluindo os quartis anteriormente omitidos na Entrega 1):

| Atributo (`F12`) | % NaN | Média | DP | Mín. | Q1 (25%) | Mediana (50%) | Q3 (75%) | Máx. | Assimetria | ANOVA $F$ | AUC Univ. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `koi_period` | 0,00 | 75,671 | 1.334,744 | 0,242 | 2,734 | 9,753 | 40,715 | 129.995,778 | 96,46 | 0,6 | 0,623 (+) |
| `koi_impact` | 3,80 | 0,735 | 3,349 | 0,000 | 0,197 | 0,537 | 0,889 | 100,806 | 23,51 | 35,9 | 0,669 (−) |
| `koi_duration` | 0,00 | 5,622 | 6,472 | 0,052 | 2,438 | 3,793 | 6,276 | 138,540 | 5,93 | 203,9 | 0,557 (−) |
| `koi_depth` | 3,80 | 23.791,344 | 82.242,685 | 0,000 | 159,900 | 421,100 | 1.473,400 | 1.541.400,0 | 5,26 | 758,8 | 0,605 (−) |
| `koi_prad` | 3,80 | 102,892 | 3.077,639 | 0,080 | 1,400 | 2,390 | 14,930 | 200.346,000 | 52,12 | 3,7 | **0,680 (−)** |
| `koi_teq` | 3,80 | 1.085,386 | 856,351 | 25,000 | 539,000 | 878,000 | 1.379,000 | 14.667,000 | 3,51 | 943,5 | 0,663 (−) |
| `koi_steff` | 3,80 | 5.706,823 | 796,858 | 2.661,0 | 5.310,0 | 5.767,0 | 6.112,0 | 15.896,000 | 0,75 | 336,0 | 0,606 (−) |
| `koi_slogg` | 3,80 | 4,310 | 0,433 | 0,047 | 4,218 | 4,438 | 4,543 | 5,364 | −3,43 | 185,0 | 0,556 (+) |
| `koi_srad` | 3,80 | 1,729 | 6,127 | 0,109 | 0,829 | 1,000 | 1,345 | 229,908 | 20,95 | 47,0 | 0,561 (−) |
| `koi_insol` | 3,36 | 7.745,737 | 159.204,665 | 0,000 | 20,150 | 141,600 | 870,290 | 10.947.554,6 | 49,95 | 18,1 | 0,665 (−) |
| `koi_model_snr` | 3,80 | 259,895 | 795,807 | 0,000 | 12,000 | 23,000 | 78,000 | 9.054,700 | 5,31 | 631,0 | 0,618 (−) |
| `koi_kepmag` | 0,01 | 14,265 | 1,385 | 6,966 | 13,440 | 14,520 | 15,322 | 20,003 | −0,80 | 27,7 | 0,529 (+) |

A tabela a seguir consolida os **30 atributos físicos adicionais de `F42`** (completando 100% dos 42 preditores retidos, ordenados por poder discriminativo univariado em ROC-AUC):

| Atributo Adicional (`F42 \ F12`) | Bloco Físico | % NaN | Média | DP | Q1 | Mediana | Q3 | Assimetria | AUC Univ. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `koi_fwm_stat_sig` | Centróide | 11,25 | 0,151 | 0,253 | 0,000 | 0,006 | 0,196 | 1,76 | **0,762 (+)** |
| `koi_incl` | Trânsito/Órbita | 3,81 | 82,469 | 15,224 | 83,920 | 88,500 | 89,770 | −3,04 | **0,708 (+)** |
| `koi_dor` | Trânsito/Órbita | 3,80 | 76,736 | 845,275 | 5,358 | 15,460 | 45,370 | 90,62 | **0,681 (+)** |
| `koi_smet` | Estrela | 4,04 | −0,124 | 0,282 | −0,260 | −0,100 | 0,070 | −1,38 | **0,668 (+)** |
| `koi_srho` | Estrela | 3,36 | 9,164 | 53,808 | 0,229 | 0,957 | 2,897 | 12,56 | **0,656 (+)** |
| `koi_max_sngle_ev` | Objeto/Sinal TCE | 11,94 | 176,846 | 770,902 | 3,998 | 5,590 | 16,948 | 10,69 | **0,654 (−)** |
| `koi_dicco_msky` | Centróide | 6,26 | 1,867 | 2,989 | 0,170 | 0,610 | 2,160 | 5,13 | **0,651 (−)** |
| `koi_ror` | Trânsito/Órbita | 3,80 | 0,284 | 3,307 | 0,012 | 0,021 | 0,095 | 23,97 | **0,651 (−)** |
| `koi_dikco_msky` | Centróide | 5,96 | 1,813 | 2,986 | 0,210 | 0,583 | 1,970 | 5,55 | **0,647 (−)** |
| `koi_num_transits` | Objeto/Sinal TCE | 11,94 | 385,007 | 545,756 | 41,000 | 143,000 | 469,000 | 2,01 | 0,630 (−) |
| `koi_ldm_coeff1` | Trânsito/Órbita | 3,80 | 0,408 | 0,106 | 0,327 | 0,392 | 0,464 | 0,91 | 0,626 (+) |
| `koi_sma` | Trânsito/Órbita | 3,80 | 0,224 | 0,566 | 0,038 | 0,085 | 0,214 | 54,11 | 0,626 (+) |
| `koi_max_mult_ev` | Objeto/Sinal TCE | 11,94 | 1.025,665 | 4.154,122 | 10,733 | 19,254 | 71,998 | 8,57 | 0,607 (−) |
| `koi_ldm_coeff2` | Trânsito/Órbita | 3,80 | 0,254 | 0,065 | 0,229 | 0,271 | 0,300 | −1,22 | 0,607 (−) |
| `koi_smass` | Estrela | 3,80 | 1,024 | 0,349 | 0,845 | 0,974 | 1,101 | 2,55 | 0,565 (−) |
| `koi_gmag` | Estrela (mag) | 0,43 | 14,831 | 1,502 | 13,897 | 15,064 | 15,936 | −0,65 | 0,535 (+) |
| `koi_rmag` | Estrela (mag) | 0,09 | 14,222 | 1,384 | 13,393 | 14,471 | 15,275 | −0,76 | 0,528 (+) |
| `koi_imag` | Estrela (mag) | 1,61 | 14,075 | 1,293 | 13,294 | 14,318 | 15,063 | −0,74 | 0,523 (+) |
| `koi_zmag` | Estrela (mag) | 6,41 | 13,992 | 1,230 | 13,276 | 14,254 | 14,943 | −1,00 | 0,521 (+) |
| `koi_dikco_mdec` | Centróide | 5,96 | −0,077 | 2,554 | −0,390 | −0,017 | 0,300 | −2,77 | 0,520 (+) |
| `koi_dikco_mra` | Centróide | 5,96 | −0,024 | 2,382 | −0,310 | −0,004 | 0,290 | 0,71 | 0,515 (+) |
| `koi_jmag` | Estrela (mag) | 0,26 | 12,993 | 1,292 | 12,253 | 13,236 | 13,968 | −0,95 | 0,513 (+) |
| `koi_dicco_mdec` | Centróide | 6,26 | −0,045 | 2,574 | −0,387 | 0,000 | 0,300 | −2,86 | 0,513 (+) |
| `koi_dicco_mra` | Centróide | 6,26 | −0,012 | 2,407 | −0,320 | 0,000 | 0,309 | 0,73 | 0,513 (+) |
| `koi_hmag` | Estrela (mag) | 0,26 | 12,621 | 1,267 | 11,915 | 12,834 | 13,551 | −1,02 | 0,509 (+) |
| `koi_kmag` | Estrela (mag) | 0,26 | 12,543 | 1,268 | 11,843 | 12,744 | 13,485 | −1,06 | 0,509 (+) |
| `koi_fwm_sdeco` | Centróide | 4,76 | −0,166 | 20,535 | −0,680 | −0,034 | 0,500 | 5,25 | 0,506 (+) |
| `koi_fwm_pdeco` | Centróide | 8,54 | −0,001 | 0,093 | −0,0002 | 0,000 | 0,0002 | −14,39 | 0,504 (+) |
| `koi_fwm_prao` | Centróide | 8,68 | −0,0001 | 0,058 | −0,0002 | 0,000 | 0,0002 | −35,54 | 0,504 (−) |
| `koi_fwm_srao` | Centróide | 4,76 | −0,316 | 20,255 | −0,600 | −0,001 | 0,570 | −10,51 | 0,503 (−) |

*(Nota: os 8 deslocamentos direcionais de centróide apresentam AUC univariada próxima de 0,50 por serem simétricos em torno de zero com sinal $\pm$; sua informação discriminativa reside no módulo do afastamento — capturado diretamente por `koi_dicco_msky`, `koi_dikco_msky` e `koi_fwm_stat_sig`, além de modelos não lineares que exploram a magnitude bilateral.)*

#### Visualizações Autossuficientes da EDA (Distribuições, Relações e Padrão MNAR)

![Distribuições Completas dos 12 Atributos Físicos de F12](results/figures/fig01_eda_distributions_f12.png)

A Figura 1 exibe integralmente os **12 histogramas e 12 boxplots** de `F12` (em $\log_{10}(1+x)$ para as 8 variáveis com cauda severa). Evidencia-se a coexistência de ordens de grandeza incompatíveis (de `koi_impact` em $[0; 100,8]$ até `koi_insol` em $[0; 1,09\times 10^7]$) e assimetrias extremas (`koi_period`: 96,46; `koi_prad`: 52,12; `koi_insol`: 49,95), onde extremos não representam necessariamente erros de coleta, mas assinaturas físicas de binárias eclipsantes (ex.: os 5 maiores raios estimados atingem $46.743$ a $200.346\,R_\oplus$, sendo 4 de 5 `FALSE POSITIVE`).

![Poder Discriminativo F42 vs F12, Correlações de Spearman e Três Dispersões Físicas](results/figures/fig02_eda_correlations_and_scatters.png)

A Figura 2 sintetiza três evidências que fundamentam diretamente a modelagem:
- **Painel (a):** os **três atributos físicos de maior poder discriminativo isolado da base** (`koi_fwm_stat_sig` = 0,762; `koi_incl` = 0,708; `koi_dor` = 0,681), assim como `koi_smet` (0,668), `koi_srho` (0,656) e `koi_dicco_msky` (0,651), **estavam fora de `F12`**, justificando objetivamente a expansão para `F42`.
- **Painel (b):** o heatmap de Spearman revela colinearidade monotônica quase perfeita em `koi_teq × koi_insol` ($\rho = 1,00$, pois $T_{\text{eq}} \propto S^{1/4}$), `koi_srad × koi_slogg` ($\rho = -0,98$) e `koi_period × koi_teq` ($\rho = -0,90$), além de `koi_depth × koi_prad` ($\rho = 0,80$).
- **Painéis (c)–(e):** exibem **todas as três dispersões físicas** (incluindo a terceira dispersão, `koi_srad × koi_slogg`, ausente no relatório da Entrega 1): (c) sinais profundos e de alto SNR ocorrem abundantemente entre falsos positivos (binárias eclipsantes), impedindo separação por limiar simples; (d) `koi_teq × koi_insol` colapsa numa curva quase determinística em escala log-log; (e) `koi_srad × koi_slogg` traça a sequência principal e o ramo de gigantes estelares com forte sobreposição entre classes.

![Diagnóstico MNAR e Deslocamento Geométrico sob RobustScaler](results/figures/fig03_eda_missingness_mnar.png)

A Figura 3 revela um achado crítico que conecta a EDA ao pré-processamento: **(a)** as 363 linhas com ausência simultânea nos 8 atributos físicos de trânsito/estrela correspondem 100% a `koi_fittype = 'none'` (falha no ajuste de trânsito) e concentram **70,80% de `FALSE POSITIVE`** (67,9% no bloco de 9 NaNs, $n=321$; **92,9%** no subgrupo de 8 NaNs com insolação presente, $n=42$; apenas **2 de 2.748 planetas confirmados** estão nesse bloco, 0,07%); **(b)** devido às caudas pesadas à direita, a diferença $(\text{Média} - \text{Mediana})/\text{IQR}$ atinge **+17,79** em `koi_depth`, **+8,94** em `koi_insol`, **+7,43** em `koi_prad` e **+3,59** em `koi_model_snr` — mecanismo que explicará o comportamento das imputações na Seção 4.1.1.

---

### 3.2 Protocolo Experimental, Controle de Leakage e Ambiente Computacional

- **Validação cruzada externa (10-fold):** `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)` agrupado por **`kepid`**. Como 938 estrelas abrigam múltiplos KOIs (2.288 objetos = 23,9% da base; até 7 KOIs na mesma estrela; 110 estrelas misturam classes 0 e 1), o agrupamento impede vazamento de parâmetros estelares entre treino e teste. A tabela abaixo comprova **zero estrelas compartilhadas** em todos os 10 folds e estratificação estável entre 49,37% e 49,48% de positivos:

| Fold | $n_{\text{treino}}$ | $n_{\text{teste}}$ | Estrelas Treino | Estrelas Teste | Estrelas Compartilhadas | Positivos Teste (%) | FP Teste | Positivos Teste |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8.607 | 957 | 7.388 | 826 | **0** | 49,43% | 484 | 473 |
| 2 | 8.607 | 957 | 7.387 | 827 | **0** | 49,43% | 484 | 473 |
| 3 | 8.607 | 957 | 7.392 | 822 | **0** | 49,43% | 484 | 473 |
| 4 | 8.608 | 956 | 7.397 | 817 | **0** | 49,37% | 484 | 472 |
| 5 | 8.608 | 956 | 7.392 | 822 | **0** | 49,37% | 484 | 472 |
| 6 | 8.608 | 956 | 7.394 | 820 | **0** | 49,37% | 484 | 472 |
| 7 | 8.608 | 956 | 7.396 | 818 | **0** | 49,37% | 484 | 472 |
| 8 | 8.608 | 956 | 7.397 | 817 | **0** | 49,37% | 484 | 472 |
| 9 | 8.607 | 957 | 7.391 | 823 | **0** | 49,43% | 484 | 473 |
| 10 | 8.608 | 956 | 7.392 | 822 | **0** | 49,48% | 483 | 473 |

- **Ajuste de hiperparâmetros sem viés otimista (Nested CV 10×3):** dentro de cada fold externo de treino, executou-se busca em grade exaustiva (`GridSearchCV` equivalente) sobre **3 folds internos** de `StratifiedGroupKFold` agrupados por `kepid` (`random_state = 42 + fold`), selecionando hiperparâmetros exclusivamente por **ROC-AUC interna**. O pipeline vencedor de cada fold externo foi então reajustado sobre todo o treino do fold externo e avaliado uma única vez no fold externo de teste.
- **Zero pipeline leakage:** todas as etapas de pré-processamento (`fit`) foram ajustadas estritamente sobre o conjunto de treino de cada fold interno ou externo.
- **Medição controlada de custo computacional:** o reajuste final e a predição (`predict` + `predict_proba`) de cada fold externo foram cronometrados separadamente sob `threadpool_limits(limits=1)` e `n_jobs=1`, garantindo comparação justa de tempo entre algoritmos sequenciais e paralelizáveis.
- **Ambiente computacional:** Linux WSL2 (`x86_64`), Python `3.14.4`, `scikit-learn 1.9.1`, `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `joblib 1.6.0`, `threadpoolctl 3.8.0`. Semente global fixada em `SEED = 42`.

---

### 3.3 Modelos, Pipelines Específicos e Espaços de Busca de Hiperparâmetros

A partir das evidências obtidas no estudo ampliado de pré-processamento (Seção 4.1), cada família recebeu o pipeline tecnicamente adequado à sua geometria (mantendo a ordem fixa `Imputação [+ Indicador] → [Transformação Yeo-Johnson] → Classificador`, ajustada dentro de cada fold):
- **Modelos sensíveis a escala/caudas (`kNN`, `Logistic Regression`, `MLP`):** `SimpleImputer(median, add_indicator=True) → PowerTransformer(yeo-johnson)` — lineariza caudas com `skew` até 96 e explicita o padrão MNAR.
- **Árvores e Ensembles (`Decision Tree`, `Random Forest`, `Bagging`, `Gradient Boosting`, `HistGradientBoosting`):** `SimpleImputer(median, add_indicator=True)` — preserva a invariância monotônica e a interpretabilidade física dos cortes sem custo extra de transformação.
- **Naive Bayes (`GaussianNB`):** `SimpleImputer(median, add_indicator=False) → PowerTransformer(yeo-johnson)` — **sem** `MissingIndicator`, pois o Exp 2C revelou que os ~35 indicadores binários colineares violam severamente a hipótese de independência condicional (derrubando a AUC em `−0,1313`).

| Modelo (Biblioteca `scikit-learn`) | Grupo CIN0144 | Espaço de Busca (Grid) | Configs | Hiperparâmetro Modal em `F42` (10 folds) | Justificativa Técnica das Faixas |
|---|---|---|---:|---|---|
| `KNeighborsClassifier` | kNN | `n_neighbors`: `[7, 15, 21, 31]`; `weights`: `['uniform', 'distance']`; `p`: `[1, 2]` | 16 | `k=21, p=1, distance` (4/10; `k ∈ {21,31}` em 9/10) | Contrasta `k=7` da E2 com o platô ótimo `15–31` do Exp 2D; ponderação por distância vs voto uniforme; $L_1$ vs $L_2$ em alta dimensão. |
| `DecisionTreeClassifier` | Árvore de Decisão | `max_depth`: `[5, 8, 12, None]`; `min_samples_leaf`: `[5, 20]`; `criterion`: `['gini', 'entropy']` | 16 | `gini, max_depth=None, min_samples_leaf=20` (9/10) | Controla o compromisso viés-variância entre árvores rasas (subajuste) e profundas podadas por folha mínima. |
| `LogisticRegression` | Regressão Logística | `C`: `[0.01, 0.1, 1.0, 10.0, 100.0]`; `l1_ratio`: `[0.0, 1.0]` (`solver='liblinear'`) | 10 | `C=1.0, l1_ratio=1.0 (L1)` (9/10) | Escala logarítmica de regularização; testa seleção esparsa $L_1$ vs contração densa $L_2$ diante de colinearidade entre magnitudes e órbita. |
| `MLPClassifier` | MLP | `hidden_layer_sizes`: `[(64,), (128,64), (64,32)]`; `alpha`: `[1e-4, 1e-2, 1e-1]` (`early_stopping=True`) | 9 | `(128, 64), alpha=0.01` (6/10) | Compara 1 vs 2 camadas ocultas (capacidade não linear) sob regularização $L_2$ moderada/forte com parada antecipada. |
| `RandomForestClassifier` | Ensemble (Random Forest) | `max_depth`: `[12, 20, None]`; `min_samples_leaf`: `[1, 4]`; `max_features`: `['sqrt', 0.35]` (`n_estimators=150`) | 12 | `max_depth=None, max_features=0.35, min_samples_leaf=4` (3/10) | Avalia profundidade, suavização foliar e grau de descorrelação entre árvores (`sqrt` ≈ 6 vs 35% ≈ 15 features). |
| `BaggingClassifier` | Ensemble (Bagging) | `n_estimators`: `[60, 120]`; `max_samples`: `[0.7, 1.0]`; `estimator__max_depth`: `[12, None]` | 8 | `n_est=120, max_samples=0.7, max_depth=None` (6/10) | Contrasta diretamente com RF ao usar 100% das features por divisão, variando tamanho do ensemble e subamostragem de linhas. |
| `GradientBoostingClassifier` | Ensemble (Boosting) | `n_estimators`: `[100, 180]`; `learning_rate`: `[0.05, 0.1]`; `max_depth`: `[3, 5]` | 8 | `lr=0.05, max_depth=5, n_est=180` (6/10) | Compromisso clássico do boosting sequencial entre taxa de aprendizado, número de estágios e ordem das interações (`max_depth`). |
| `HistGradientBoostingClassifier` | Ensemble (Boosting) | `learning_rate`: `[0.03, 0.08]`; `max_leaf_nodes`: `[31, 63]`; `min_samples_leaf`: `[20, 50]`; `l2_regularization`: `[0.0, 1.0]` | 16 | `lr=0.08, max_leaf_nodes=63, min_leaf=20, l2=1.0` (4/10) | Boosting por histogramas (crescimento *leaf-wise*): controla complexidade foliar, suavização por amostra e penalização $L_2$. |
| `GaussianNB` | Naive Bayes | `var_smoothing`: `[1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 1.0]` | 6 | `var_smoothing=0.1` (10/10) | Suavização de variância em escala logarítmica sobre dados normalizados por Yeo-Johnson (estabiliza densidades sob colinearidade residual). |

### 3.4 Métricas de Avaliação
Todos os modelos são reportados por **Média ± Desvio-Padrão amostral (`ddof=1`) nos 10 folds externos** para **ROC-AUC** (métrica primária, independente de limiar), **F1-score**, **Acurácia**, **Precisão**, **Recall**, **PR-AUC** (*Average Precision*), **Matriz de Confusão Média** (contagem média/fold e taxas FPR/FNR) e **tempos médios de treino e inferência separados**.

---

## 4. Resultados e Discussões

### 4.1 Efeito e Interações do Pré-processamento (Sanando as 5 Críticas da Entrega 2)

#### 4.1.1 Investigação do "Empate" entre Imputações: Diluição + Efeito MNAR Implícito
Na Entrega 2, a comparação entre `SimpleImputer(mean)` e `SimpleImputer(median)` sobre `F12` com kNN(`k=7`) encerrou-se como empate descritivo (`ΔF1` de `+0,0003` a `+0,0059`, abaixo do DP entre folds `~0,012`), embora `mean` tenha superado `median` em **todos os 12 contextos pareados**. O **Experimento 2A** (10-fold CV) decompôs o desempenho entre registros **completos** e registros **com ao menos um `NaN`** em `F12` e `F42`, revelando a explicação causal completa:

| Pipeline de Imputação e Escala (`kNN k=7`) | `F12` AUC Global | `F12` F1 Global | `F12` Acc Completos ($n=9.200$) | `F12` Acc **Só NaNs** ($n=364$) | `F12` Recall FP nos NaNs | Dist. NaNs ao Centro (`F12`) | `F42` AUC Global (`kNN`) | `F42` AUC Global (`LogReg`) | `F42` AUC Global (`RF`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mean + Robust` | 0,8892 | 0,8168 | 0,8202 | **0,6611** | 0,8599 | **16,51** | 0,9371 | 0,9368 | 0,9648 |
| `median + Robust` | 0,8863 | 0,8106 | 0,8164 | 0,6135 | 0,7899 | 5,21 | 0,9299 | 0,9197 | 0,9646 |
| `median+MissingInd + Robust` | 0,8883 | 0,8143 | 0,8180 | **0,6626** | **0,8620** | 6,65 | 0,9371 | 0,9412 | 0,9646 |
| `Robust -> KNNImputer(7)` | 0,8821 | 0,8115 | 0,8192 | **0,5349** | 0,5899 | 30,69 | 0,9312 | 0,9323 | 0,9610 |
| `Robust -> IterativeImputer` | 0,8877 | 0,8149 | 0,8189 | 0,6601 | 0,8682 | 25,22 | 0,9363 | 0,9324 | 0,9648 |
| `mean + YeoJohnson` | 0,8970 | 0,8217 | 0,8266 | 0,6420 | 0,8405 | 3,95 | 0,9435 | 0,9382 | 0,9648 |
| `median + YeoJohnson` | 0,8963 | 0,8231 | 0,8281 | 0,6397 | 0,8339 | 1,87 | 0,9396 | 0,9301 | 0,9646 |
| **`median+MissingInd + YeoJohnson`** | **0,8968** | **0,8234** | **0,8285** | 0,6395 | 0,8369 | 15,79 | **0,9450** | **0,9421** | **0,9647** |
| `YeoJohnson -> KNNImputer(7)` | 0,8904 | 0,8195 | 0,8265 | **0,5479** | 0,5333 | 3,00 | 0,9352 | 0,9360 | 0,9598 |

![Investigação do Empate entre Imputações](results/figures/fig04_prep_imputation_mechanism.png)

Os números e a Figura 4 comprovam **três conclusões fundamentais**:
1. **Por que empataram globalmente em `F12`:** apenas **364 de 9.564 linhas (3,81%)** e **3.226 de 114.768 células (2,81%)** possuem qualquer valor ausente em `F12`. Os 96,19% restantes ficam inalterados (`acc_complete ≈ 0,816–0,820`), diluindo qualquer divergência nos 3,81% afetados abaixo do DP entre folds (~0,010).
2. **Por que `mean` superou `median` sistematicamente sob `RobustScaler`:** a mediana projeta os 363 registros `koi_fittype='none'` (70,8% FP) no centro denso do espaço (`dist = 5,21`), misturando-os a milhares de objetos normais (~50/50), gerando acurácia de apenas **61,35%** nos NaNs (e catastróficos **35,17%** em `LogReg`!). Já a média — puxada pelas caudas extremas (+17,79 IQRs em `koi_depth`, +8,94 em `koi_insol`, +7,43 em `koi_prad`) — projeta todos os 363 registros juntos para uma região remota (`dist = 16,51`), fazendo com que os vizinhos mais próximos de cada registro ausente sejam outros registros `fittype='none'` (70,8% FP). **A média atuou acidentalmente como um `MissingIndicator` implícito**, elevando a acurácia nos NaNs para **66,11%** (`LogReg`: **70,67%**) — efeito reproduzido de forma limpa e controlada por **`median + MissingIndicator`** (**66,26%** em kNN; **70,28%** em `LogReg`).
3. **O empate desaparece em `F42` e o `KNNImputer` piora o desempenho sob MNAR:** em `F42`, ~23% das linhas possuem ao menos um NaN (sobretudo nos atributos de sinal TCE e centróide). A diferença global torna-se nítida: **`median + MissingIndicator + YeoJohnson`** atinge **0,9450** em `kNN` (+0,0054 sobre mediana pura) e **0,9421** em `LogReg` (**+0,0120 em AUC e +0,0231 em F1** sobre mediana pura, com acurácia nos registros com NaN saltando de **70,68% → 78,60%**). Em contrapartida, **`KNNImputer`** (mesmo escalado *antes* da imputação!) **degrada todos os três modelos** (`F12` só NaNs despenca para **53,49%** em kNN e **52,18%** em RF; `F42` RF cai de 0,9647 para 0,9598), além de custar **>200× mais tempo** (`16,7 s` vs `0,08 s`), porque tenta reconstruir valores de ajustes falhos a partir de poucos atributos presentes, **destruindo a informação preditiva contida no próprio fato de o ajuste ter falhado**.

---

#### 4.1.2 Justificativa Empírica do Número de Atributos (`k`) na Seleção
O **Experimento 2B** varreu `k` ao longo de toda a faixa em `F12` (`k ∈ {2,4,6,8,10,12}`) e `F42` (`k ∈ {4,8,12,16,20,25,30,36,42}`), comparando `f_classif` nos dados brutos (como na E2), `f_classif` pós-Yeo-Johnson, `mutual_info_classif` e seleção embarcada por importância de `RandomForest` (todos ajustados estritamente dentro de cada fold):

![Curva de Varredura de k na Seleção de Atributos](results/figures/fig05_prep_selection_curve.png)

- **Por que `SelectKBest(f_classif, k=8)` falhou na Entrega 2:** sob assimetria extrema (`skew` até 96,5), a variância intraclasse explode e destrói a estatística paramétrica $F$ da ANOVA. Em `F12`, `koi_prad` (maior AUC univariada = 0,680) recebeu $F=3,7$, `koi_insol` (AUC = 0,665) recebeu $F=18,1$ e `koi_period` (AUC = 0,623) recebeu $F=0,6$ — sendo **descartadas em 4 de 5 folds**! Na Figura 5(a), a curva vermelha (`f_classif` bruto + Robust) fica sistematicamente abaixo das demais e cresce até `k=12` (**0,8863** vs **0,8743** em `k=8`; sob Yeo-Johnson, **0,8963** em `k=12` vs **0,8732** em `k=8`). Logo, **em `F12`, manter todos os 12 atributos é estritamente superior a truncar em `k=8`**.
- **Comportamento divergente por família em `F42`:**
  - Para **`kNN(k=15)`** (Figura 5b), surge um **cotovelo claro em $k \in [16, 20]$**: com importância RF ou `f_classif` pós-Yeo-Johnson, o pico ocorre em **`k=20`** (**AUC = 0,9546**, F1 = 0,8792), superando `k=42` (**AUC = 0,9465**, F1 = 0,8676) em **+0,0081 AUC** — manifestação direta da maldição da dimensionalidade em distâncias quando se adicionam atributos de menor poder discriminativo (como as 7 magnitudes correlacionadas).
  - Para **`RandomForest`** (Figura 5c) e **`Logistic Regression`**, o desempenho cresce rapidamente até `k=16..20` (RF já alcança 0,9641 em `k=20`) e continua ganhando marginalmente até **`k=36..42`** (`RF`: pico **0,9657** em `k=36` e **0,9651** em `k=42`; `LogReg`: pico **0,9301** em `k=42`), pois subamostragem de nós e regularização $L_1$/$L_2$ absorvem redundâncias sem sofrer degradação métrica. Assim, manter **`F42`** completo no benchmark final (com regularização $L_1$ na `LogReg` e subamostragem no RF/Boosting) preserva 100% da informação física comparável entre todos os 9 modelos.

---

#### 4.1.3 Grade Ampliada e Análise de Interações entre Etapas e Famílias de Modelos
O **Experimento 2C** ampliou o espaço da E2 (de 24 combinações em 1 modelo) para **30 combinações Escala × Redução** em `F12` e `F42` (painéis a–b da Figura 6) e **48 combinações de 8 Pipelines × 6 Famílias de Modelos** em `F42` (painel c), incluindo explicitamente `PowerTransformer(Yeo-Johnson)`, `QuantileTransformer`, `PCA(90%/95%)`, `LDA`, `SelectKBest(MI)`, `OneHotEncoder(koi_fittype, koi_sparprov)` e `Oversampling 50/50`:

| Pipeline Avaliado em `F42` (10-fold CV — ROC-AUC Média) | kNN | LogReg | MLP | GaussianNB | DecisionTree | RandomForest |
|---|---:|---:|---:|---:|---:|---:|
| `P0: Mediana (sem escala)` | 0,8607 | 0,9001 | 0,8825 | 0,8289 | 0,9209 | 0,9646 |
| `P1: Mediana + Standard` | 0,9165 | 0,9198 | 0,9388 | 0,8765 | 0,9209 | **0,9647** |
| `P2: Mediana + Robust` | 0,9427 | 0,9197 | 0,9418 | 0,8710 | 0,9208 | 0,9646 |
| `P3: Med+MissInd + YeoJohnson` | **0,9519** | 0,9421 | 0,9595 | **0,7452** | 0,9224 | **0,9647** |
| `P4: YJ+MissInd + PCA(95%)` | 0,9514 | 0,9110 | 0,9565 | 0,8832 | **0,8966** | **0,9546** |
| `P5: YJ+MissInd + SelectKBest(MI,20)` | 0,9494 | 0,9023 | 0,9506 | **0,8929** | 0,9219 | 0,9585 |
| `P6: YJ+MissInd + OneHot(cat)` | 0,9509 | **0,9431** | **0,9621** | 0,7432 | **0,9246** | 0,9646 |
| `P7: YJ+MissInd + Oversample50/50` | 0,9518 | 0,9421 | 0,9608 | 0,7446 | **0,9246** | 0,9645 |

![Interações entre Etapas de Pré-processamento e Famílias de Modelos](results/figures/fig06_prep_interactions.png)

Cinco **interações não aditivas** sobressaem com explicação matemática direta:
1. **`RobustScaler × PCA(95%)` vs `Yeo-Johnson × PCA(95%)`:** em `F12`, `Robust + PCA(95%)` derruba a AUC do kNN de `0,888` para `0,826` (`−0,062`) e em `F42` de `0,937` para `0,872` (`−0,065`), retendo apenas **2–3 componentes** em `F12` e **5 componentes** em `F42`. Por quê? O `RobustScaler` divide pelo IQR mas **não comprime outliers**: `koi_prad` e `koi_insol` atingem $>10^4$ IQRs, monopolizando $>95\%$ da variância total e fazendo o PCA descartar quase todo o sinal discriminativo! Quando substituímos `RobustScaler` por **`PowerTransformer(Yeo-Johnson)`**, a compressão de caudas distribui a variância de forma equilibrada (retendo 24–25 componentes em `F42`), e `Yeo-Johnson + PCA(95%)` praticamente preserva a AUC (`0,945 → 0,943`).
2. **Invariância afim do `LDA`:** na Figura 6(b), `LDA` aplicado a `none`, `minmax`, `standard` e `robust` produz exatamente **0,896** (superando `none/none` em **+0,066**!) porque a projeção discriminante linear é invariante a reescalonamentos lineares; somente transformações *não lineares* (`Yeo-Johnson`, **0,915**) alteram e melhoram a separabilidade linear do LDA.
3. **Descoberta crítica — `MissingIndicator × GaussianNB`:** enquanto `P3` (`Med+MissInd + YeoJohnson`) gera os maiores ganhos para `kNN` (+0,091 sobre `P0`), `MLP` (+0,077) e `LogReg` (+0,042), ele **derruba `GaussianNB` de `0,8765` (`P1`) para `0,7452` (`−0,1313`)**. A causa é estrutural: os ~35 indicadores binários de ausência são **100% colineares em blocos** (os 8 atributos de trânsito/estrela geram 8 indicadores idênticos; os 6 de `dicco` geram 6 idênticos) e têm variância quase nula na classe `CONFIRMED`, multiplicando indevidamente o mesmo evento dezenas de vezes na verossimilhança ingênua. Ao ortogonalizar com `PCA(95%)` (`P4`) ou filtrar os indicadores com `SelectKBest(MI, 20)` (`P5`), o `GaussianNB` se recupera integralmente (**0,8832** e **0,8929** — e chega a **0,8968** no benchmark final sem `MissingIndicator`!).
4. **`PCA(95%) × Modelos de Árvore`:** enquanto `DecisionTree` e `RandomForest` são rigorosamente invariantes a `P0`/`P1`/`P2`/`P3` (`RF = 0,9646–0,9647`), aplicar **`PCA(95%)` (`P4`) degrada ambos** (`DT`: `0,9224 → 0,8966`; `RF`: `0,9647 → 0,9546`), pois combinações lineares ortogonais rotacionam os eixos físicos e exigem muito mais cortes ortogonais (*staircase approximation*) para reconstruir fronteiras simples em `koi_prad` ou `koi_dikco_msky`.
5. **Encoding categórico (`P6`) e Balanceamento (`P7`):** adicionar `OneHotEncoder(koi_fittype, koi_sparprov)` (`P6` vs `P3`) traz efeito nulo/marginal em `RF` (`−0,0001`), `kNN` (`−0,0010`) e `LogReg` (`+0,0010`) e discreto ganho em `MLP` (`+0,0026`), evidenciando que `MissingIndicator` já captura quase integralmente a sinalização de `koi_fittype='none'`. Já o *random oversampling* exato 50/50 (`P7` vs `P3`) produz variação nula em todas as 6 famílias (`|ΔAUC| ≤ 0,0022`), **comprovando empiricamente** que o balanceamento é desnecessário para a proporção natural de 50,60% / 49,40%.

---

#### 4.1.4 Definição Empírica do Número de Vizinhos ($k$) no `KNeighborsClassifier` e no `KNNImputer`
Para corrigir a ausência de justificativa de `k=7` na Entrega 2, o **Experimento 2D** avaliou o compromisso **viés-variância** em 10 folds para $k \in \{1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51\}$ sob `uniform` vs `distance` e Manhattan ($p=1$) vs Euclidiana ($p=2$), além de $n_{\text{neighbors}} \in \{3, 5, 7, 11, 15\}$ no `KNNImputer` (aplicado *após* `PowerTransformer`):

![Sensibilidade do Número de Vizinhos em kNN e KNNImputer](results/figures/fig07_prep_neighbors_sensitivity.png)

- **Trade-off viés-variância no `KNeighborsClassifier` (Figura 7a–b):**
  - Para **$k=1$**, o classificador memoriza o treino (`AUC treino = 1,000`), mas sofre alta variância e fronteiras ruidosas em validação (`F42`: **0,8552**; `F12`: **0,7842**).
  - Entre **$k=3$ e $k=11$**, o ganho de generalização é acentuado (`F42` Manhattan `distance`: `0,9240 → 0,9400 → 0,9466` em `k=7` → `0,9511` em `k=11`), enquanto a AUC de treino cai suavemente (`0,985 → 0,970` sob `uniform`), fechando a lacuna de overfitting. Nota-se que **`k=7` fixado na Entrega 2** (escolha ímpar correta para evitar empates em votação binária uniforme) ainda se situava **antes do platô ótimo**, perdendo `−0,0059` AUC em `F42` e `−0,0105` em `F12` frente a `k=21`.
  - O **platô ótimo ocorre em $k \in [15, 31]$**: em `F42`, o máximo ocorre em **`k=21`** Manhattan `distance` (**AUC = 0,9524 ± 0,0042**, F1 = 0,8750 ± 0,0043) e `k=31` Euclidiana `distance` (0,9524 ± 0,0043); em `F12`, o máximo ocorre em **`k=21`** Euclidiana `distance` (**AUC = 0,9100 ± 0,0051**, F1 = 0,8285 ± 0,0069). A ponderação por distância (`weights='distance'`) supera consistentemente `uniform` em toda a faixa $k \ge 5$ ao atenuar vizinhos distantes na fronteira.
  - Para **$k \ge 41$–$51$**, o aumento de viés (suavização excessiva de subestruturas locais) inicia queda suave tanto em AUC (`0,9524 → 0,9514`) quanto em F1 (`0,8784 → 0,8694`).
- **Sensibilidade de `n_neighbors` no `KNNImputer` (Figura 7c):** a variação entre $k_{\text{imp}} = 3$ e $k_{\text{imp}} = 15$ é mínima (`F12`: `0,9021` a `0,9032`; `F42`: `0,9406` a `0,9417`), sempre inferior a `median + MissingIndicator + YeoJohnson` (`0,9519` em `F42` com `k=15`), com custo de 12–20 s por fold em `F42` — confirmando a decisão técnica de adotar mediana + indicador em vez de `KNNImputer`.

---

### 4.2 Comparação Geral dos 6 Grupos de Modelos (10-fold Nested CV — `F42` vs `F12`)

#### Desempenho Consolidado em `F42` (Conjunto Principal, Ordenado por ROC-AUC)

| # | Modelo | Grupo CIN0144 | ROC-AUC (Média ± DP) | F1-score (Média ± DP) | Acurácia (Média ± DP) | Precisão | Recall | PR-AUC | Treino/Fold (s) | Inferência/Fold (ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`HistGradientBoosting`** | **Ensemble (Boosting)** | **0,9673 ± 0,0020** | **0,8938 ± 0,0068** | **0,8955 ± 0,0068** | 0,8981 | 0,8897 | **0,9682** | 2,78 | 37,2 |
| 2 | `Gradient Boosting` | Ensemble (Boosting) | 0,9648 ± 0,0026 | 0,8923 ± 0,0084 | 0,8940 ± 0,0086 | 0,8963 | 0,8885 | 0,9640 | 29,89 | 20,3 |
| 3 | `Random Forest` | Ensemble (Random Forest) | 0,9647 ± 0,0021 | 0,8884 ± 0,0058 | 0,8909 ± 0,0059 | 0,8989 | 0,8783 | 0,9648 | 9,10 | 58,3 |
| 4 | `MLP` | MLP | 0,9620 ± 0,0049 | 0,8880 ± 0,0081 | 0,8907 ± 0,0080 | **0,8999** | 0,8766 | 0,9629 | 6,85 | 25,1 |
| 5 | `Bagging` | Ensemble (Bagging) | 0,9618 ± 0,0024 | 0,8834 ± 0,0054 | 0,8859 ± 0,0055 | 0,8929 | 0,8743 | 0,9625 | 36,80 | 144,7 |
| 6 | `kNN` | kNN | 0,9520 ± 0,0042 | 0,8724 ± 0,0056 | 0,8689 ± 0,0057 | 0,8401 | 0,9073 | 0,9480 | 1,91 | **542,0** |
| 7 | `Logistic Regression` | Regressão Logística | 0,9424 ± 0,0070 | 0,8743 ± 0,0080 | 0,8754 ± 0,0082 | 0,8714 | 0,8775 | 0,9410 | 2,81 | 13,2 |
| 8 | `Decision Tree` | Árvore de Decisão | 0,9387 ± 0,0083 | 0,8677 ± 0,0102 | 0,8698 ± 0,0097 | 0,8717 | 0,8641 | 0,9296 | **0,32** | **3,6** |
| 9 | `Gaussian Naive Bayes` | Naive Bayes | 0,8968 ± 0,0119 | 0,8267 ± 0,0073 | 0,8003 ± 0,0094 | 0,7238 | **0,9638** | 0,8742 | 2,75 | 31,8 |

#### Impacto Pareado da Representação: `F42` vs `F12` (Mesmos 10 Folds Externos)

| Modelo | AUC `F12` | AUC `F42` | $\Delta\text{AUC}$ (Média ± DP) | F1 `F12` | F1 `F42` | $\Delta\text{F1}$ (Média ± DP) | $\Delta\text{Acurácia}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `HistGradientBoosting` | 0,9244 ± 0,0060 | **0,9673 ± 0,0020** | **+0,0429 ± 0,0056** | 0,8372 | **0,8938** | **+0,0566 ± 0,0092** | +0,0569 |
| `Gradient Boosting` | 0,9199 ± 0,0070 | 0,9648 ± 0,0026 | +0,0449 ± 0,0067 | 0,8353 | 0,8923 | +0,0569 ± 0,0086 | +0,0583 |
| `Random Forest` | 0,9194 ± 0,0066 | 0,9647 ± 0,0021 | +0,0453 ± 0,0071 | 0,8292 | 0,8884 | +0,0592 ± 0,0117 | +0,0608 |
| `MLP` | 0,9221 ± 0,0039 | 0,9620 ± 0,0049 | +0,0399 ± 0,0052 | 0,8300 | 0,8880 | +0,0579 ± 0,0155 | +0,0567 |
| `Bagging` | 0,9176 ± 0,0057 | 0,9618 ± 0,0024 | +0,0442 ± 0,0050 | 0,8296 | 0,8834 | +0,0537 ± 0,0073 | +0,0549 |
| `kNN` | 0,9092 ± 0,0048 | 0,9520 ± 0,0042 | +0,0428 ± 0,0046 | 0,8256 | 0,8724 | +0,0468 ± 0,0080 | +0,0452 |
| `Logistic Regression` | 0,8232 ± 0,0173 | 0,9424 ± 0,0070 | **+0,1192 ± 0,0172** | 0,7747 | 0,8743 | **+0,0996 ± 0,0129** | **+0,1184** |
| `Decision Tree` | 0,8861 ± 0,0074 | 0,9387 ± 0,0083 | +0,0526 ± 0,0111 | 0,8056 | 0,8677 | +0,0620 ± 0,0141 | +0,0639 |
| `Gaussian Naive Bayes` | 0,8090 ± 0,0148 | 0,8968 ± 0,0119 | **+0,0877 ± 0,0088** | 0,7616 | 0,8267 | +0,0651 ± 0,0122 | +0,0565 |

Todos os 9 modelos apresentam ganhos maciços e altamente consistentes em `F42` (razão $\Delta/\text{DP} \in [6,4;\, 10,0]$ em AUC!), **reduzindo simultaneamente o erro e a variância entre folds** (por exemplo, o DP de AUC do `HistGradientBoosting` cai 3×, de `0,0060` para `0,0020`, e o da `Logistic Regression` cai de `0,0173` para `0,0070`). Em `F12`, o `kNN` da Entrega 2 (`median__robust__none`: AUC 0,8853, F1 0,8081) já evolui para **0,9092 / 0,8256** apenas com o pré-processamento corrigido (`Yeo-Johnson + MissingIndicator`) e ajuste de `k`; ao expandir para `F42` e adotar `HistGradientBoosting`, o projeto salta para **AUC = 0,9673** e **F1 = 0,8938** (**+8,20 p.p. em AUC e +8,57 p.p. em F1 sobre o melhor baseline da Entrega 2**).

#### Visualizações Comparativas Obrigatórias

![Curvas ROC Comparativas em F42 e F12](results/figures/fig08_models_roc_curves.png)

A Figura 8 confirma o domínio completo de `F42` sobre `F12` ao longo de toda a faixa de FPR. No regime operacional de baixo alarme falso ($\text{FPR} \le 0,10$, crucial para não desperdiçar horas de telescópio), `HistGradientBoosting`, `Gradient Boosting` e `Random Forest` já atingem $\text{TPR} \approx 0,88\text{–}0,89$, enquanto em `F12` nenhum modelo supera $\text{TPR} \approx 0,74$ nesse mesmo regime.

![Matrizes de Confusão Médias por Fold em F42](results/figures/fig09_models_confusion_matrices.png)

A Figura 9 permite interpretar os tipos de erro no contexto astronômico (cada fold contém em média 483,9 FPs reais e 472,5 candidatos/confirmados reais):
- **Falso Positivo (FP — classificar falso positivo como candidato/planeta):** custa tempo de observação espectroscópica em alvos que são binárias eclipsantes. `MLP` (**46,2 FP/fold**, 9,5%), `Random Forest` (**46,8**, 9,7%) e `HistGradientBoosting` (**47,8**, 9,9%) atingem as menores taxas de FP (~90% de especificidade).
- **Falso Negativo (FN — descartar candidato/planeta real como falso positivo):** representa perda científica de potenciais mundos habitáveis ou raros. `HistGradientBoosting` (**52,1 FN/fold**, 11,0%) e `Gradient Boosting` (**52,7**, 11,2%) reduzem FNs em ~10% em relação a `Random Forest` (57,5) e `MLP` (58,3), obtendo o melhor equilíbrio global (`F1 = 0,8938`).
- **Assimetria extrema no `Gaussian Naive Bayes` e `kNN`:** o `GaussianNB` erra apenas **17,1 FN/fold** (Recall **96,4%**), mas dispara **173,9 FP/fold** (FPR **35,9%**, precisão 72,4%), tornando-o inviável para triagem com limiar 0,5; o `kNN` exibe viés mais brando na mesma direção (**90,7% Recall** vs **16,9% FPR**).

![Boxplots entre Folds e Trade-off Desempenho vs Tempo](results/figures/fig10_models_boxplots_and_time.png)

A Figura 10 evidencia nos painéis (a)–(b) que as caixas de AUC de `F42` e `F12` **nem sequer se sobrepõem** em nenhum dos 9 modelos, demonstrando ganho estatisticamente inequívoco em todos os 10 folds. O painel (c) expõe a fronteira de Pareto entre desempenho e custo computacional (medido em 1 thread): **`HistGradientBoosting`** ocupa o canto superior esquerdo ideal (**AUC 0,9673** em apenas **2,78 s/fold** de treino e **37 ms** de inferência), superando `Gradient Boosting` (**10,8× mais lento** no treino: 29,89 s), `Bagging` (**13,2× mais lento**: 36,80 s) e `Random Forest` (**3,3× mais lento**: 9,10 s). O `kNN` destaca-se pelo **maior círculo** do gráfico: apesar de treino rápido (1,91 s, dominado pelo `PowerTransformer`), sua **inferência leva 542 ms/fold** — **150× mais lenta que `Decision Tree` (3,6 ms)** e **14,6× mais lenta que `HistGradientBoosting`**.

---

### 4.3 Interpretabilidade Física e Discussão Crítica Integrada

![Interpretabilidade via Permutation Importance em F42](results/figures/fig11_models_interpretability.png)

A análise de *Permutation Importance* em ROC-AUC nos 10 folds externos (Figura 11) conecta diretamente o aprendizado de máquina à astrofísica da missão Kepler:
1. **Dominância dos diagnósticos de centróide e geometria de trânsito (explicando `F42 ≫ F12`):** nos dois melhores ensembles (`HistGradientBoosting` e `Random Forest`), os atributos de maior impacto são **`koi_dikco_msky`** (deslocamento do fotocentro em trânsito em relação ao catálogo KIC — assinatura física direta de binárias eclipsantes de fundo!), **`koi_prad`** (raio estimado: objetos gigantes $>20\,R_\oplus$ são quase sempre estrelas companheiras ou anãs marrons), **`koi_dor`** (razão $a/R_\star$, ligada à densidade estelar e duração esperada do trânsito), **`koi_ror`** ($R_p/R_\star$), **`koi_depth`**, **`koi_model_snr`**, **`koi_smet`** (metalicidade estelar — planetas gigantes e sistemas multiplanetários correlacionam-se com metalicidade), **`koi_max_sngle_ev`** e **`koi_fwm_stat_sig`**. **Dez dos quinze atributos mais importantes do `HistGradientBoosting` não existiam em `F12`!**
2. **Por que a `Logistic Regression` deu o maior salto (+11,92 p.p. em AUC) de `F12` para `F42`:** a Figura 11(c) mostra que a `Logistic Regression` atribui importância dominante a `koi_ror` ($\Delta\text{AUC}=0,293$), `koi_sma` ($0,121$), `koi_srad` ($0,111$), `koi_prad` ($0,109$), `koi_dor` ($0,087$), `koi_depth` ($0,084$) e `koi_dikco_msky` ($0,078$). Fisicamente, o raio planetário satisfaz a identidade multiplicativa $R_p = (R_p/R_\star) \cdot R_\star$ e a profundidade satisfaz $\delta \approx (R_p/R_\star)^2$; após a transformação **Yeo-Johnson** (que aproxima o logaritmo nas caudas positivas), essas identidades não lineares tornam-se **combinações lineares**! Em `F12`, `koi_ror` e `koi_dikco_msky` estavam ausentes, limitando o hiperplano linear a AUC = 0,8232; em `F42`, o modelo linear regularizado ($L_1$, $C=1,0$ em 9/10 folds) explora tanto o deslocamento de centróide quanto desvios consistentes entre profundidade, razão de raios e raio estelar, saltando para **AUC = 0,9424** e **F1 = 0,8743** (chegando inclusive a superar `kNN` em F1 e Acurácia!).
3. **Propriedades algorítmicas explicando o ranking entre os 6 grupos:**
   - **Boosting (`HistGradientBoosting` 0,9673; `Gradient Boosting` 0,9648) > `Random Forest` (0,9647) > `Bagging` (0,9618):** a diferença entre `Random Forest` e `Bagging` (`+0,0029` AUC, `+0,0050` F1, com **4× menos tempo de treino**) comprova empiricamente o valor da subamostragem de atributos (`max_features`) para descorrelacionar árvores quando poucos atributos dominantes (`koi_dikco_msky`, `koi_prad`, `koi_dor`) monopolizam os splits raiz no Bagging. O `HistGradientBoosting` supera todos ao combinar redução sequencial de viés, crescimento *leaf-wise* (`max_leaf_nodes=63`) e regularização $L_2$, capturando interações sutis entre centróide, duração e geometria orbital com a menor variância entre folds (`DP = 0,0020`).
   - **`MLP` (0,9620):** aproxima-se muito dos ensembles em `F42` (e foi o #2 em `F12` com `0,9221`!), alcançando a **maior Precisão** de todos os modelos (`89,99%`), graças à arquitetura de 2 camadas ocultas `(128, 64)` sobre atributos normalizados por Yeo-Johnson, mas exige pré-processamento cuidadoso e exibe DP de AUC 2,5× maior que `HistGradientBoosting` (`0,0049` vs `0,0020`).
   - **`kNN` (0,9520):** apesar da melhora expressiva sobre a E2 (via `Yeo-Johnson + MissingIndicator` e `k=21`, Manhattan), sofre com a dimensionalidade de `F42` (como provou o Exp 2B, onde `k=20` atributos superou `k=42`) e com o alto custo de inferência ($O(N \cdot d)$).
   - **`Decision Tree` (0,9387):** uma única árvore profunda (`min_samples_leaf=20`) não consegue representar fronteiras diagonais nem somar evidências de múltiplos sinais fracos simultaneamente, perdendo `−2,86 p.p.` em AUC para `HistGradientBoosting` e exibindo 4× mais variância (`DP = 0,0083`).
   - **`Gaussian Naive Bayes` (0,8968):** mesmo após remover os indicadores binários colineares e aplicar Yeo-Johnson + `var_smoothing=0,1` (escolhido em 10/10 folds justamente para amortecer colinearidades residuais entre as 7 magnitudes estelares e pares como `koi_teq`/`koi_insol`), a violação da independência condicional distorce a calibração das probabilidades e gera 35,9% de FPs.

#### Matriz Comparativa Consolidada nos 4 Eixos Obrigatórios (`F42`)

| Modelo (Grupo) | Desempenho Preditivo | Robustez (Estabilidade & Escala) | Interpretabilidade | Custo Computacional (Treino / Inferência) |
|---|---|---|---|---|
| **`HistGradientBoosting`** *(Boosting)* | **Excelente** (1º em AUC `0,9673`, F1 `0,8938`, Acc `0,8955`, PR-AUC `0,9682`) | **Muito Alta** (menor DP de AUC: `0,0020`; invariante a escala monotônica) | **Moderada** (*Permutation Importance* clara e consistente entre folds) | **Muito Baixo** (`2,78 s` treino / `37 ms` inferência) |
| **`Gradient Boosting`** *(Boosting)* | **Muito Alto** (2º em AUC `0,9648`, F1 `0,8923`) | **Muito Alta** (`DP AUC = 0,0026`; invariante a escala) | **Moderada** (importâncias e dependência parcial) | **Alto no treino** (`29,89 s` / `20 ms`) |
| **`Random Forest`** *(RF)* | **Muito Alto** (3º em AUC `0,9647`, 2ª Precisão `0,8989`) | **Muito Alta** (`DP AUC = 0,0021`; resistente a outliers e escala) | **Moderada** (*Permutation Importance* consistente) | **Moderado** (`9,10 s` / `58 ms`) |
| **`MLP`** *(Rede Neural)* | **Alto** (AUC `0,9620`, 1ª Precisão `0,8999`) | **Moderada** (`DP AUC = 0,0049`; altamente dependente de Yeo-Johnson) | **Baixa** (caixa-preta; exige explicadores pós-hoc) | **Moderado** (`6,85 s` / `25 ms`) |
| **`Bagging`** *(Bagging)* | **Alto** (AUC `0,9618`, F1 `0,8834`) | **Alta** (`DP AUC = 0,0024`; invariante a escala) | **Moderada** (média de árvores) | **Muito Alto** (`36,80 s` / `145 ms`) |
| **`kNN`** *(Instâncias)* | **Bom** (AUC `0,9520`, 2º Recall `0,9073`, F1 `0,8724`) | **Moderada** (sensível a escala, dimensão e distância) | **Local/Moderada** (explicável pelos vizinhos mais próximos) | **Alto na inferência** (`1,91 s` / **`542 ms`**) |
| **`Logistic Regression`** *(Linear)* | **Bom** (AUC `0,9424`, F1 `0,8743`, maior salto em `F42`) | **Moderada** (`DP AUC = 0,0070`; sensível a outliers e caudas) | **Muito Alta** (coeficientes esparsos $L_1$ diretos e auditáveis) | **Muito Baixo** (`2,81 s` / `13 ms`) |
| **`Decision Tree`** *(Árvore)* | **Intermediário** (AUC `0,9387`, F1 `0,8677`) | **Baixa** (`DP AUC = 0,0083`, `DP F1 = 0,0102`) | **Máxima** (regras *if-then* legíveis diretamente) | **Mínimo** (**`0,32 s` / `3,6 ms`**) |
| **`Gaussian Naive Bayes`** *(NB)* | **Limitado** (AUC `0,8968`, F1 `0,8267`, FPR `35,9%`) | **Baixa** (`DP AUC = 0,0119`; quebra severamente sob indicadores colineares) | **Alta** (verossimilhanças Gaussianas por atributo) | **Baixo** (`2,75 s` / `32 ms`) |

---

## 5. Conclusões

O projeto **ExoplanetHunter** atingiu integralmente seus objetivos: estruturou uma auditoria rigorosa das 153 colunas do catálogo Kepler KOI Cumulative com controle estrito de *data leakage* nos três níveis (alvo/vetting, agrupamento por estrela `kepid` e isolamento de pipeline em 10-fold Nested CV), resolveu empiricamente todas as fragilidades de pré-processamento das Entregas 1 e 2 e avaliou comparativamente todos os 6 grupos obrigatórios de classificadores.

**Abordagem recomendada:** **`HistGradientBoostingClassifier`** treinado sobre o conjunto físico ampliado **`F42`** com **`SimpleImputer(strategy='median', add_indicator=True)`**. Essa combinação alcança o melhor equilíbrio global entre **desempenho preditivo** (`AUC = 0,9673 ± 0,0020`, `PR-AUC = 0,9682`, `F1 = 0,8938 ± 0,0068`, `Acurácia = 0,8955 ± 0,0068`), **robustez** (menor variância entre folds e invariância a escalonamento monotônico), **eficiência computacional** (`2,78 s` de treino e `37 ms` de inferência por fold em 1 thread — >10× mais rápido que Gradient Boosting clássico e Bagging) e **coerência astrofísica** (priorizando deslocamento de centróide `koi_dikco_msky`, raio planetário `koi_prad`, geometria $a/R_\star$ `koi_dor` e profundidade/SNR). Quando transparência paramétrica linear for requisito prioritário, **`Logistic Regression` ($L_1$, $C=1,0$) com `median + MissingIndicator + Yeo-Johnson`** constitui alternativa sólida (`AUC = 0,9424`, `F1 = 0,8743`, inferência em `13 ms`).

**Lições centrais de pré-processamento:** (1) a escolha dos atributos físicos (`F42` vs `F12`) foi o fator isolado de maior impacto (+4,0 a +11,9 p.p. em AUC); (2) preservar o padrão MNAR das falhas de ajuste (`MissingIndicator`) supera imputadores multivariados complexos (`KNNImputer`), exceto em `GaussianNB` onde indicadores binários colineares violam a independência condicional; (3) `PowerTransformer(Yeo-Johnson)` corrige simultaneamente a assimetria extrema, o colapso do `PCA` sob `RobustScaler` e a falha do filtro `f_classif` bruto; e (4) balanceamento artificial não traz ganho diante da distribuição natural 50,6% / 49,4%.

**Limitações do estudo:** (a) 41,84% da classe positiva é composta por objetos `CANDIDATE` ainda não confirmados observacionalmente, introduzindo ruído de rótulo inerente ao catálogo; (b) o estudo utiliza apenas parâmetros tabulares ajustados, sem processar curvas de luz brutas ou imagens de diferença de pixel; (c) os resultados referem-se a uma única missão/catálogo (Kepler DR25 cumulativo), não medindo generalização *out-of-domain* para outros telescópios; e (d) todas as métricas de classificação discreta usaram o limiar padrão $0,5$.

**Trabalhos futuros:** (1) calibração probabilística (*Platt scaling* / regressão isotônica) e otimização do limiar de decisão conforme a razão de custo real entre horas de follow-up (FP) e perda de planetas (FN); (2) validação externa cruzada em alvos da missão **TESS** (catálogo TOI); (3) formulação multiclasse ou hierárquica separando `CONFIRMED`, `CANDIDATE` e subtipos de falsos positivos (binárias eclipsantes vs contaminação de centróide); e (4) arquiteturas multimodais integrando curvas de luz (1D-CNN/Transformers) aos 42 atributos físicos tabulares.

---

## 6. Referências

1. **NASA Exoplanet Archive.** *Kepler Objects of Interest (KOI) — Cumulative Table.* NASA Exoplanet Science Institute, IPAC/Caltech. DOI: [`10.26133/NEA4`](https://doi.org/10.26133/NEA4). Snapshot congelado em 30/09/2026 (`SELECT * FROM cumulative`).
2. **NASA Exoplanet Archive.** *Kepler Objects of Interest (KOI) Table Column Definitions.* Disponível em: https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html.
3. **Thompson, S. E., et al.** (2018). *Planetary Candidates Observed by Kepler. VIII. A Fully Automated Catalog with Measured Completeness and Reliability Based on Data Release 25.* The Astrophysical Journal Supplement Series, 235(2), 38.
4. **Pedregosa, F., et al.** (2011). *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830. (Versão utilizada: `1.9.1`).
5. **Breiman, L.** (1996). *Bagging Predictors.* Machine Learning, 24(2), 123–140.
6. **Breiman, L.** (2001). *Random Forests.* Machine Learning, 45(1), 5–32.
7. **Friedman, J. H.** (2001). *Greedy Function Approximation: A Gradient Boosting Machine.* Annals of Statistics, 29(5), 1189–1232.
8. **Ke, G., et al.** (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* Advances in Neural Information Processing Systems (NeurIPS), 30. (Base algorítmica do `HistGradientBoostingClassifier`).
9. **Yeo, I.-K., & Johnson, R. A.** (2000). *A New Family of Power Transformations to Improve Normality or Symmetry.* Biometrika, 87(4), 954–959.
10. **Cover, T., & Hart, P.** (1967). *Nearest Neighbor Pattern Classification.* IEEE Transactions on Information Theory, 13(1), 21–27.
11. **Rumelhart, D. E., Hinton, G. E., & Williams, R. J.** (1986). *Learning Representations by Back-Propagating Errors.* Nature, 323, 533–536.
12. **Varma, S., & Simon, R.** (2006). *Bias in Error Estimation When Using Cross-Validation for Model Selection.* BMC Bioinformatics, 7, 91. (Fundamentação do protocolo Nested CV).
