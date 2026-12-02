"""Constrói e opcionalmente executa notebooks/03_final_experiments.ipynb."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import nbformat as nbf
from nbclient import NotebookClient


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python (.venv) exoplanet-hunter",
        "language": "python",
        "name": "python3",
    }

    cells = [
        nbf.v4.new_markdown_cell(
            """# **ExoplanetHunter — Entrega Final (CIN0144)**
**Experimentos Integrados: Auditoria F12 vs F42, Pré-processamento Ampliado e Benchmark 10-fold Nested CV**

Este notebook consolida, valida e apresenta de forma reprodutível os experimentos da entrega final do projeto **ExoplanetHunter** sobre o snapshot congelado da tabela `KOI Cumulative` do NASA Exoplanet Archive (`data/cumulative.csv`, DOI `10.26133/NEA4`).

- **Preservação histórica:** os notebooks `01_eda.ipynb` (Entrega 1) e `02_preprocessing.ipynb` (Entrega 2), bem como `src/pipelines.py`, `src/experiments.py` e `results/preprocessing_*.{csv,json}`, permanecem intactos.
- **Reprodutibilidade:** toda a lógica experimental reside nos módulos `src/final_config.py`, `src/final_eda.py`, `src/final_preprocessing.py` e `src/final_modeling.py`. Defina `RECOMPUTE = True` abaixo para reexecutar todos os treinos do zero; com `RECOMPUTE = False`, o notebook carrega e audita os artefatos já persistidos em `results/`."""
        ),
        nbf.v4.new_code_cell(
            """from pathlib import Path
import json
import sys
import pandas as pd
import numpy as np
from IPython.display import Image, display

ROOT = Path.cwd() if (Path.cwd() / "data").is_dir() else Path.cwd().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.final_config import (
    EXPECTED_DATA_SHA256,
    F12_FEATURES,
    F42_FEATURES,
    FIGURES_DIR,
    RESULTS_DIR,
    load_dataset,
)

RECOMPUTE = False  # Altere para True para reexecutar todos os experimentos do zero

if RECOMPUTE:
    from src import final_eda, final_preprocessing, final_modeling
    final_eda.run_all()
    final_preprocessing.run_all()
    final_modeling.run_all()

raw, y, groups = load_dataset(verify_hash=True)
meta = json.loads((RESULTS_DIR / "final_metadata.json").read_text(encoding="utf-8"))
print(f"Snapshot validado: {raw.shape[0]} registros × {raw.shape[1]} colunas | SHA-256: {meta['data_sha256'][:16]}...")
print(f"Protocolo externo: {meta['cv_outer']} | Grupo: {meta['group_column']} ({meta['n_groups']} estrelas)")
print(f"Conjuntos comparados: F12 ({len(F12_FEATURES)} atributos) vs F42 ({len(F42_FEATURES)} atributos)")
display(pd.Series(meta["versions"], name="Versão").to_frame())"""
        ),
        nbf.v4.new_markdown_cell(
            """## 1. Auditoria das 153 Colunas, Critério F12 vs F42 e Esquema 10-Fold (`kepid`)
Abaixo consolidamos o destino de 100% das 153 colunas, as estatísticas descritivas completas (incluindo Q1, Mediana, Q3, assimetria e ROC-AUC univariada) e a verificação de zero vazamento de estrelas nos 10 folds."""
        ),
        nbf.v4.new_code_cell(
            """tax_sum = pd.read_csv(RESULTS_DIR / "final_eda_taxonomy_summary.csv")
fold_scheme = pd.read_csv(RESULTS_DIR / "final_fold_scheme_10fold.csv")
desc_f12 = pd.read_csv(RESULTS_DIR / "final_eda_descriptive_f12.csv")
desc_f42 = pd.read_csv(RESULTS_DIR / "final_eda_descriptive_f42.csv")

assert tax_sum["n_columns"].sum() == 153
assert (fold_scheme["shared_stars"] == 0).all()

print("Taxonomia disjunta das 153 colunas:")
display(tax_sum)
print("Esquema 10-fold StratifiedGroupKFold (zero estrelas compartilhadas):")
display(fold_scheme.round(4))
print("Estatísticas descritivas completas de F12 (com Q1, Mediana e Q3):")
display(desc_f12[["feature", "missing_pct", "mean", "std", "min", "q1", "median", "q3", "max", "skew", "univariate_roc_auc"]].round(3))
print("Top 15 atributos de F42 por poder discriminativo univariado (ROC-AUC):")
display(desc_f42[["feature", "block", "in_F12", "missing_pct", "q1", "median", "q3", "skew", "anova_f", "univariate_roc_auc"]].head(15).round(3))"""
        ),
        nbf.v4.new_code_cell(
            """for fname in [
    "fig01_eda_distributions_f12.png",
    "fig02_eda_correlations_and_scatters.png",
    "fig03_eda_missingness_mnar.png",
]:
    display(Image(filename=str(FIGURES_DIR / fname)))"""
        ),
        nbf.v4.new_markdown_cell(
            """## 2. Estudo Ampliado de Pré-processamento e Interações (Correções da Entrega 2)
Investigamos em 10-fold CV:
- **(2A)** Por que `mean` e `median` empataram globalmente em F12 (diluição nos 3,81% com NaN + deslocamento geométrico MNAR sob `RobustScaler`), comparando com `MissingIndicator`, `KNNImputer` (escalado antes) e `IterativeImputer`.
- **(2B)** Varredura empírica de `k` atributos em F12 e F42 (`f_classif` bruto vs pós-Yeo-Johnson vs `mutual_info` vs RF embarcado).
- **(2C)** Grade ampliada (30 combinações Escala × Redução em F12 e F42) e interações `Pipeline × 6 Famílias de Modelos` (incluindo `OneHotEncoder` de `koi_fittype`/`koi_sparprov` e verificação empírica de balanceamento).
- **(2D)** Curvas de sensibilidade do número de vizinhos `k` (`KNeighborsClassifier` e `KNNImputer`)."""
        ),
        nbf.v4.new_code_cell(
            """imp_sum = pd.read_csv(RESULTS_DIR / "final_prep_imputation_summary.csv")
sel_sum = pd.read_csv(RESULTS_DIR / "final_prep_selection_k_summary.csv")
sr_grid = pd.read_csv(RESULTS_DIR / "final_prep_scale_reduction_grid.csv")
fm_inter = pd.read_csv(RESULTS_DIR / "final_prep_family_interactions.csv")
knn_sens = pd.read_csv(RESULTS_DIR / "final_prep_knn_sensitivity.csv")

print("Exp 2A — Imputação em F12 com kNN(k=7) (global vs completos vs somente NaN):")
display(
    imp_sum[(imp_sum["feature_set"] == "F12") & (imp_sum["model"] == "kNN(k=7)")][
        ["imputation_pipeline", "auc_all_mean", "f1_all_mean", "acc_complete_mean", "acc_nan_only_mean", "fp_recall_nan_only_mean", "dist_nan_mean"]
    ].round(4)
)
print("Exp 2C — Interação Pipeline × Família de Modelo em F42 (ROC-AUC média em 10 folds):")
display(fm_inter.pivot(index="pipeline", columns="model", values="auc_mean").round(4))
print("Exp 2D — Top 5 configurações de KNeighborsClassifier por conjunto:")
display(knn_sens.sort_values("val_auc_mean", ascending=False).groupby("feature_set").head(5).round(4))"""
        ),
        nbf.v4.new_code_cell(
            """for fname in [
    "fig04_prep_imputation_mechanism.png",
    "fig05_prep_selection_curve.png",
    "fig06_prep_interactions.png",
    "fig07_prep_neighbors_sensitivity.png",
]:
    display(Image(filename=str(FIGURES_DIR / fname)))"""
        ),
        nbf.v4.new_markdown_cell(
            """## 3. Benchmark Final dos 6 Grupos de Modelos (10-fold Nested CV — F12 vs F42)
Avaliamos os **9 estimadores** cobrindo todos os 6 grupos obrigatórios (`kNN`, `Árvore de Decisão`, `Regressão Logística`, `MLP`, `Ensembles [Random Forest, Bagging, Gradient Boosting, HistGradientBoosting]` e `Gaussian Naive Bayes`) em **10 folds externos × 3 folds internos** agrupados por `kepid`."""
        ),
        nbf.v4.new_code_cell(
            """search_spaces = pd.read_csv(RESULTS_DIR / "final_models_search_spaces.csv")
mod_summary = pd.read_csv(RESULTS_DIR / "final_models_summary.csv")
f42_vs_f12 = pd.read_csv(RESULTS_DIR / "final_models_f42_vs_f12.csv")
perm_sum = pd.read_csv(RESULTS_DIR / "final_models_permutation_importance_summary.csv")

print("Espaços de busca de hiperparâmetros:")
display(search_spaces[["model", "group", "n_grid_points", "param_grid"]])

print("Desempenho 10-fold Nested CV em F42 (ordenado por ROC-AUC):")
f42_tbl = mod_summary[mod_summary["feature_set"] == "F42"].sort_values("auc_mean", ascending=False)
display(
    f42_tbl[
        ["model", "group", "auc_mean", "auc_std", "f1_mean", "f1_std", "accuracy_mean", "accuracy_std", "pr_auc_mean", "fit_seconds_mean", "predict_seconds_mean"]
    ].round(4)
)

print("Comparação pareada F42 vs F12 (mesmos 10 folds):")
display(f42_vs_f12.round(4))

print("Top 10 atributos por Permutation Importance (HistGradientBoosting em F42):")
display(perm_sum[perm_sum["model"] == "HistGradientBoosting"].head(10).round(5))"""
        ),
        nbf.v4.new_code_cell(
            """for fname in [
    "fig08_models_roc_curves.png",
    "fig09_models_confusion_matrices.png",
    "fig10_models_boxplots_and_time.png",
    "fig11_models_interpretability.png",
]:
    display(Image(filename=str(FIGURES_DIR / fname)))"""
        ),
        nbf.v4.new_markdown_cell(
            """## 4. Verificação Final de Integridade das Entregas Anteriores
Confirmamos que os artefatos originais das Entregas 1 e 2 (`data/cumulative.csv` e `notebooks/01_eda.ipynb`) permaneceram 100% inalterados."""
        ),
        nbf.v4.new_code_cell(
            """from hashlib import sha256
prep_meta = json.loads((RESULTS_DIR / "preprocessing_metadata.json").read_text(encoding="utf-8"))
assert sha256((ROOT / "data" / "cumulative.csv").read_bytes()).hexdigest() == prep_meta["data_sha256"]
eda_bytes = (ROOT / "notebooks" / "01_eda.ipynb").read_bytes()
eda_hashes = {sha256(eda_bytes).hexdigest(), sha256(eda_bytes.replace(b"\\n", b"\\r\\n")).hexdigest()}
assert prep_meta["eda_sha256"] in eda_hashes
assert len(list(FIGURES_DIR.glob("fig*.png"))) == 11
print("Integridade confirmada: snapshot CSV e 01_eda.ipynb inalterados; 11 figuras e todos os CSVs finais válidos.")"""
        ),
    ]

    nb.cells = cells
    out_path = ROOT / "notebooks" / "03_final_experiments.ipynb"
    nbf.write(nb, out_path)
    return out_path


def execute_notebook(nb_path: Path) -> None:
    nb = nbf.read(nb_path, as_version=4)
    client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(nb_path.parent)}})
    client.execute()
    nbf.write(nb, nb_path)


if __name__ == "__main__":
    path = build_notebook()
    print("Notebook construído:", path)
    if "--execute" in sys.argv:
        execute_notebook(path)
        print("Notebook executado e salvo com outputs:", path)
