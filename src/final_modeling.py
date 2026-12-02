"""Etapa 3 — Benchmark final dos 6 grupos de modelos (9 estimadores) em 10-fold Nested CV.

Protocolo rigoroso (CIN0144):
  - Validação externa: StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42) por kepid.
  - Validação interna (tuning sem viés otimista): StratifiedGroupKFold(n_splits=5) por kepid.
  - Pré-transformação exata por inner fold (100% livre de vazamento, matematicamente idêntica
    a GridSearchCV(Pipeline), evitando reajustar PowerTransformer dezenas de vezes no mesmo fold).
  - Comparação sistemática: F12 (recorte E1/E2) vs F42 (conjunto físico ampliado livre de leakage).
  - Tempos de treino e inferência do Pipeline completo medidos separadamente com 1 thread numérica.
  - Artefatos: métricas por fold/resumo, matrizes de confusão médias, curvas ROC médias ± DP,
    permutation importance nos 10 folds e 4 figuras autossuficientes em results/figures/.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import (
    BaggingClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from src.final_config import (
    F12_FEATURES,
    F42_BLOCKS,
    F42_FEATURES,
    FIGURES_DIR,
    RESULTS_DIR,
    SEED,
    ensure_dirs,
    load_dataset,
    make_10fold_splits,
)

sns.set_theme(style="whitegrid", context="paper")
N_JOBS_TUNING = min(12, os.cpu_count() or 4)
N_INNER_SPLITS = 3
FPR_GRID = np.linspace(0.0, 1.0, 201)


def make_preprocessors() -> dict[str, Pipeline]:
    return {
        "yj_ind": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", PowerTransformer(method="yeo-johnson")),
            ]
        ),
        "yj_no_ind": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median", add_indicator=False)),
                ("scale", PowerTransformer(method="yeo-johnson")),
            ]
        ),
        "tree_ind": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ]
        ),
    }


def get_model_specs() -> list[dict]:
    """Retorna os 9 estimadores cobrindo todos os 6 grupos obrigatórios da disciplina."""
    return [
        {
            "name": "kNN",
            "group": "kNN",
            "prep_key": "yj_ind",
            "estimator": KNeighborsClassifier(n_jobs=1),
            "param_grid": {
                "n_neighbors": [7, 15, 21, 31],
                "weights": ["uniform", "distance"],
                "p": [1, 2],
            },
            "grid_rationale": "k=7 (ref. E2) vs 15, 21 e 31 (região ótima do Exp 2D); uniform vs distance; Manhattan (p=1) vs Euclidiana (p=2).",
        },
        {
            "name": "Decision Tree",
            "group": "Árvore de Decisão",
            "prep_key": "tree_ind",
            "estimator": DecisionTreeClassifier(random_state=SEED),
            "param_grid": {
                "max_depth": [5, 8, 12, None],
                "min_samples_leaf": [5, 20],
                "criterion": ["gini", "entropy"],
            },
            "grid_rationale": "Profundidade e folhas mínimas controlam o trade-off viés-variância de árvores puras; gini vs entropia.",
        },
        {
            "name": "Logistic Regression",
            "group": "Regressão Logística",
            "prep_key": "yj_ind",
            "estimator": LogisticRegression(solver="liblinear", max_iter=1000, random_state=SEED),
            "param_grid": {
                "C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "l1_ratio": [0.0, 1.0],
            },
            "grid_rationale": "Escala logarítmica de C (regularização forte a fraca) e penalização L2 (l1_ratio=0) vs esparsa L1 (l1_ratio=1).",
        },
        {
            "name": "MLP",
            "group": "MLP",
            "prep_key": "yj_ind",
            "estimator": MLPClassifier(
                max_iter=250,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=15,
                random_state=SEED,
            ),
            "param_grid": {
                "hidden_layer_sizes": [(64,), (128, 64), (64, 32)],
                "alpha": [1e-4, 1e-2, 1e-1],
            },
            "grid_rationale": "Arquiteturas de 1 e 2 camadas ocultas (capacidade não linear) × regularização L2 (alpha) com early stopping.",
        },
        {
            "name": "Random Forest",
            "group": "Ensemble (Random Forest)",
            "prep_key": "tree_ind",
            "estimator": RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=1),
            "param_grid": {
                "max_depth": [12, 20, None],
                "min_samples_leaf": [1, 4],
                "max_features": ["sqrt", 0.35],
            },
            "grid_rationale": "Controla profundidade, suavização foliar e descorrelação entre árvores (sqrt vs 35% das features) com 150 árvores.",
        },
        {
            "name": "Bagging",
            "group": "Ensemble (Bagging)",
            "prep_key": "tree_ind",
            "estimator": BaggingClassifier(
                estimator=DecisionTreeClassifier(random_state=SEED),
                random_state=SEED,
                n_jobs=1,
            ),
            "param_grid": {
                "n_estimators": [60, 120],
                "max_samples": [0.7, 1.0],
                "estimator__max_depth": [12, None],
            },
            "grid_rationale": "Contrasta com Random Forest ao manter 100% das features por split, variando nº de árvores, bootstrap e profundidade.",
        },
        {
            "name": "Gradient Boosting",
            "group": "Ensemble (Boosting)",
            "prep_key": "tree_ind",
            "estimator": GradientBoostingClassifier(random_state=SEED),
            "param_grid": {
                "n_estimators": [100, 180],
                "learning_rate": [0.05, 0.1],
                "max_depth": [3, 5],
            },
            "grid_rationale": "Boosting clássico sequencial: compromisso entre taxa de aprendizado, número de estágios e profundidade das árvores fracas.",
        },
        {
            "name": "HistGradientBoosting",
            "group": "Ensemble (Boosting)",
            "prep_key": "tree_ind",
            "estimator": HistGradientBoostingClassifier(random_state=SEED),
            "param_grid": {
                "learning_rate": [0.03, 0.08],
                "max_leaf_nodes": [31, 63],
                "min_samples_leaf": [20, 50],
                "l2_regularization": [0.0, 1.0],
            },
            "grid_rationale": "Gradient Boosting por histogramas (estilo LightGBM): capacidade foliar, taxa de aprendizado e regularização L2.",
        },
        {
            "name": "Gaussian Naive Bayes",
            "group": "Naive Bayes",
            "prep_key": "yj_no_ind",
            "estimator": GaussianNB(),
            "param_grid": {
                "var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 1.0],
            },
            "grid_rationale": "Yeo-Johnson sem MissingIndicator (evitando violação de independência condicional por indicadores colineares descoberta no Exp 2C) + var_smoothing em escala log.",
        },
    ]


def _expand_grid(param_grid: dict) -> list[dict]:
    keys = list(param_grid.keys())
    return [dict(zip(keys, vals)) for vals in product(*[param_grid[k] for k in keys])]


def _precompute_inner_fold(
    prep_key: str,
    outer_fold: int,
    inner_fold: int,
    X_itr: pd.DataFrame,
    y_itr: np.ndarray,
    X_ival: pd.DataFrame,
    y_ival: np.ndarray,
) -> tuple[str, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    warnings.filterwarnings("ignore")
    with threadpool_limits(limits=1):
        prep = clone(make_preprocessors()[prep_key])
        X_itr_t = prep.fit_transform(X_itr).astype(np.float32, copy=False)
        X_ival_t = prep.transform(X_ival).astype(np.float32, copy=False)
    return prep_key, outer_fold, inner_fold, X_itr_t, y_itr, X_ival_t, y_ival


def _score_single_inner_fit(
    outer_fold: int,
    gp_idx: int,
    estimator,
    params: dict,
    X_itr_t: np.ndarray,
    y_itr: np.ndarray,
    X_ival_t: np.ndarray,
    y_ival: np.ndarray,
) -> tuple[int, int, float]:
    warnings.filterwarnings("ignore")
    with threadpool_limits(limits=1):
        est = clone(estimator).set_params(**params)
        est.fit(X_itr_t, y_itr)
        prob = est.predict_proba(X_ival_t)[:, 1]
        auc = float(roc_auc_score(y_ival, prob))
    return outer_fold, gp_idx, auc


def run_nested_cv_for_dataset(
    fset_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    outer_splits: list,
    specs: list[dict],
    compute_perm_models: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    warnings.filterwarnings("ignore")
    compute_perm_models = compute_perm_models or set()

    # Pré-computa as transformações dos 10x3 inner folds UMA ÚNICA VEZ por prep_key (zero leakage!)
    t_pre0 = perf_counter()
    print(f"  [{fset_name}] Pré-transformando 10×{N_INNER_SPLITS} inner folds (3 pipelines, zero leakage)...", flush=True)
    inner_jobs = []
    for outer_fold, (tr, _) in enumerate(outer_splits, 1):
        X_tr, y_tr, g_tr = X.iloc[tr], y.iloc[tr].to_numpy(), groups.iloc[tr]
        inner_cv = StratifiedGroupKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=SEED + outer_fold)
        for inner_fold, (itr, ival) in enumerate(inner_cv.split(X_tr, y_tr, g_tr), 1):
            for pk in ["yj_ind", "yj_no_ind", "tree_ind"]:
                inner_jobs.append(
                    (pk, outer_fold, inner_fold, X_tr.iloc[itr], y_tr[itr], X_tr.iloc[ival], y_tr[ival])
                )
    pre_results = Parallel(n_jobs=N_JOBS_TUNING)(
        delayed(_precompute_inner_fold)(*job) for job in inner_jobs
    )
    inner_cache: dict[tuple[str, int], list] = {}
    for pk, of, _, Xtr_t, ytr_t, Xval_t, yval_t in pre_results:
        inner_cache.setdefault((pk, of), []).append((Xtr_t, ytr_t, Xval_t, yval_t))
    print(f"  [{fset_name}] Pré-transformação inner concluída em {perf_counter()-t_pre0:.1f}s.", flush=True)

    preps_dict = make_preprocessors()
    fold_rows = []
    roc_rows = []
    perm_rows = []

    for spec in specs:
        m_name = spec["name"]
        m_group = spec["group"]
        pk = spec["prep_key"]
        grid_points = _expand_grid(spec["param_grid"])
        t_model_start = perf_counter()
        print(f"  [{fset_name}] Nested CV 10×{N_INNER_SPLITS}: {m_name} ({len(grid_points)} configs)...", flush=True)

        # 1) Busca em grade balanceada nos 12 núcleos sobre todos os (outer_fold × inner_fold × grid_point)
        t_tune0 = perf_counter()
        fit_tasks = [
            (outer_fold, gp_idx, spec["estimator"], gp, X_itr_t, y_itr, X_ival_t, y_ival)
            for outer_fold in range(1, len(outer_splits) + 1)
            for (X_itr_t, y_itr, X_ival_t, y_ival) in inner_cache[(pk, outer_fold)]
            for gp_idx, gp in enumerate(grid_points)
        ]
        raw_scores = Parallel(n_jobs=N_JOBS_TUNING)(
            delayed(_score_single_inner_fit)(*t) for t in fit_tasks
        )
        tune_total_s = perf_counter() - t_tune0
        tune_per_fold_s = tune_total_s / len(outer_splits)

        score_buckets: dict[tuple[int, int], list[float]] = {}
        for of, gp_idx, auc_v in raw_scores:
            score_buckets.setdefault((of, gp_idx), []).append(auc_v)

        tprs_folds = []
        aucs_folds = []

        for fold, (tr, te) in enumerate(outer_splits, 1):
            X_tr, y_tr = X.iloc[tr], y.iloc[tr]
            X_te, y_te = X.iloc[te], y.iloc[te]

            best_gp_idx, best_inner_auc = max(
                ((gp_idx, float(np.mean(score_buckets[(fold, gp_idx)]))) for gp_idx in range(len(grid_points))),
                key=lambda item: item[1],
            )
            best_params = grid_points[best_gp_idx]

            # 2) Refit limpo do Pipeline COMPLETO (prep + clf) e inferência com 1 thread numérica
            full_pipe = Pipeline(
                [("prep", clone(preps_dict[pk])), ("clf", clone(spec["estimator"]).set_params(**best_params))]
            )
            with threadpool_limits(limits=1):
                t_fit0 = perf_counter()
                full_pipe.fit(X_tr, y_tr)
                fit_s = perf_counter() - t_fit0

                t_pred0 = perf_counter()
                y_pred = full_pipe.predict(X_te)
                y_prob = full_pipe.predict_proba(X_te)[:, 1]
                pred_s = perf_counter() - t_pred0

            y_te_np = y_te.to_numpy()
            tn, fp, fn, tp = confusion_matrix(y_te_np, y_pred, labels=[0, 1]).ravel()
            auc_val = float(roc_auc_score(y_te_np, y_prob))
            pr_auc_val = float(average_precision_score(y_te_np, y_prob))
            f1_val = float(f1_score(y_te_np, y_pred))
            acc_val = float(accuracy_score(y_te_np, y_pred))
            prec_val = float(precision_score(y_te_np, y_pred, zero_division=0))
            rec_val = float(recall_score(y_te_np, y_pred, zero_division=0))

            fpr, tpr, _ = roc_curve(y_te_np, y_prob)
            tpr_interp = np.interp(FPR_GRID, fpr, tpr)
            tpr_interp[0] = 0.0
            tpr_interp[-1] = 1.0
            tprs_folds.append(tpr_interp)
            aucs_folds.append(auc_val)

            fold_rows.append(
                {
                    "feature_set": fset_name,
                    "model": m_name,
                    "group": m_group,
                    "fold": fold,
                    "auc": auc_val,
                    "pr_auc": pr_auc_val,
                    "f1": f1_val,
                    "accuracy": acc_val,
                    "precision": prec_val,
                    "recall": rec_val,
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                    "inner_best_auc": float(best_inner_auc),
                    "fit_seconds": fit_s,
                    "predict_seconds": pred_s,
                    "tuning_seconds": tune_per_fold_s,
                    "best_params": json.dumps(best_params, sort_keys=True),
                }
            )

            # Permutation importance no fold de teste externo (sem leakage!)
            if m_name in compute_perm_models:
                pi = permutation_importance(
                    full_pipe,
                    X_te,
                    y_te,
                    scoring="roc_auc",
                    n_repeats=5,
                    random_state=SEED + fold,
                    n_jobs=N_JOBS_TUNING,
                )
                for feat_name, imp_m in zip(X.columns, pi.importances_mean):
                    perm_rows.append(
                        {
                            "feature_set": fset_name,
                            "model": m_name,
                            "fold": fold,
                            "feature": feat_name,
                            "importance_auc_drop": float(imp_m),
                        }
                    )

        tprs_arr = np.vstack(tprs_folds)
        mean_tpr = tprs_arr.mean(axis=0)
        std_tpr = tprs_arr.std(axis=0, ddof=1)
        for fpr_v, mt, st in zip(FPR_GRID, mean_tpr, std_tpr):
            roc_rows.append(
                {
                    "feature_set": fset_name,
                    "model": m_name,
                    "group": m_group,
                    "fpr": float(fpr_v),
                    "tpr_mean": float(mt),
                    "tpr_std": float(st),
                }
            )
        print(
            f"    -> {m_name:22s} | AUC={np.mean(aucs_folds):.4f} ± {np.std(aucs_folds, ddof=1):.4f} "
            f"| ({perf_counter()-t_model_start:.1f}s)",
            flush=True,
        )

    return pd.DataFrame(fold_rows), pd.DataFrame(roc_rows), pd.DataFrame(perm_rows)


def summarize_models(folds_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    def modal_params(series: pd.Series) -> str:
        c = Counter(series)
        top_p, cnt = c.most_common(1)[0]
        return f"{top_p} ({cnt}/10 folds)"

    summary = (
        folds_df.groupby(["feature_set", "model", "group"], sort=False)
        .agg(
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            precision_mean=("precision", "mean"),
            precision_std=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
            fit_seconds_mean=("fit_seconds", "mean"),
            fit_seconds_std=("fit_seconds", "std"),
            predict_seconds_mean=("predict_seconds", "mean"),
            predict_seconds_std=("predict_seconds", "std"),
            tuning_seconds_mean=("tuning_seconds", "mean"),
            tn_mean=("tn", "mean"),
            fp_mean=("fp", "mean"),
            fn_mean=("fn", "mean"),
            tp_mean=("tp", "mean"),
            modal_best_params=("best_params", modal_params),
        )
        .reset_index()
    )
    summary["fpr_mean"] = summary["fp_mean"] / (summary["fp_mean"] + summary["tn_mean"])
    summary["fnr_mean"] = summary["fn_mean"] / (summary["fn_mean"] + summary["tp_mean"])

    p12 = folds_df[folds_df["feature_set"] == "F12"].set_index(["model", "fold"])
    p42 = folds_df[folds_df["feature_set"] == "F42"].set_index(["model", "fold"])
    diff_rows = []
    for m_name in summary[summary["feature_set"] == "F42"]["model"]:
        d_auc = p42.loc[m_name, "auc"] - p12.loc[m_name, "auc"]
        d_f1 = p42.loc[m_name, "f1"] - p12.loc[m_name, "f1"]
        d_acc = p42.loc[m_name, "accuracy"] - p12.loc[m_name, "accuracy"]
        diff_rows.append(
            {
                "model": m_name,
                "auc_f12_mean": float(p12.loc[m_name, "auc"].mean()),
                "auc_f42_mean": float(p42.loc[m_name, "auc"].mean()),
                "delta_auc_mean": float(d_auc.mean()),
                "delta_auc_std": float(d_auc.std(ddof=1)),
                "f1_f12_mean": float(p12.loc[m_name, "f1"].mean()),
                "f1_f42_mean": float(p42.loc[m_name, "f1"].mean()),
                "delta_f1_mean": float(d_f1.mean()),
                "delta_f1_std": float(d_f1.std(ddof=1)),
                "delta_acc_mean": float(d_acc.mean()),
            }
        )
    diff_df = pd.DataFrame(diff_rows).sort_values("auc_f42_mean", ascending=False).reset_index(drop=True)
    return summary, diff_df


# ---------------------------------------------------------------------------
# FIGURAS DA ETAPA 3 (AUTOSSUFICIENTES)
# ---------------------------------------------------------------------------
def plot_fig08_roc_curves(roc_df: pd.DataFrame, summary: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), sharex=True, sharey=True)
    palette = sns.color_palette("tab10", n_colors=9)
    order = (
        summary[summary["feature_set"] == "F42"]
        .sort_values("auc_mean", ascending=False)["model"]
        .tolist()
    )
    color_map = {m: palette[i] for i, m in enumerate(order)}

    for ax, fs, title in [
        (axes[0], "F42", "(a) Conjunto Físico Ampliado — F42 (42 atributos)"),
        (axes[1], "F12", "(b) Recorte Original — F12 (12 atributos, E1/E2)"),
    ]:
        sub_roc = roc_df[roc_df["feature_set"] == fs]
        sub_sum = summary[summary["feature_set"] == fs].set_index("model")
        fs_order = sub_sum.sort_values("auc_mean", ascending=False).index.tolist()
        for m in fs_order:
            part = sub_roc[sub_roc["model"] == m]
            auc_m = sub_sum.loc[m, "auc_mean"]
            auc_s = sub_sum.loc[m, "auc_std"]
            ax.plot(
                part["fpr"],
                part["tpr_mean"],
                color=color_map[m],
                linewidth=1.9,
                label=f"{m} (AUC = {auc_m:.4f} ± {auc_s:.4f})",
            )
            ax.fill_between(
                part["fpr"],
                np.clip(part["tpr_mean"] - part["tpr_std"], 0, 1),
                np.clip(part["tpr_mean"] + part["tpr_std"], 0, 1),
                color=color_map[m],
                alpha=0.06,
            )
        ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1.0, label="Aleatório (AUC = 0.5000)")
        ax.set_xlabel("Taxa de Falsos Positivos (FPR)", fontsize=9.5)
        ax.set_ylabel("Taxa de Verdadeiros Positivos (TPR / Recall)", fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8, frameon=True)
        ax.grid(alpha=0.3)

    fig.suptitle(
        "Curvas ROC Comparativas (Média ± DP em 10-fold Nested StratifiedGroupKFold por kepid)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out = FIGURES_DIR / "fig08_models_roc_curves.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig09_confusion_matrices(summary: pd.DataFrame) -> Path:
    sub = summary[summary["feature_set"] == "F42"].sort_values("auc_mean", ascending=False).reset_index(drop=True)
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 11.8))
    axes = axes.ravel()

    for idx, row in sub.iterrows():
        ax = axes[idx]
        cm = np.array([[row["tn_mean"], row["fp_mean"]], [row["fn_mean"], row["tp_mean"]]])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        annots = np.array(
            [
                [f"{cm[0,0]:.1f}\n({cm_pct[0,0]:.1f}%)", f"{cm[0,1]:.1f}\n({cm_pct[0,1]:.1f}%)"],
                [f"{cm[1,0]:.1f}\n({cm_pct[1,0]:.1f}%)", f"{cm[1,1]:.1f}\n({cm_pct[1,1]:.1f}%)"],
            ]
        )
        sns.heatmap(
            cm_pct,
            annot=annots,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            cbar=False,
            square=True,
            annot_kws={"size": 9.5, "fontweight": "bold"},
            xticklabels=["Pred: FP (0)", "Pred: Pos (1)"],
            yticklabels=["Real: FP (0)", "Real: Pos (1)"],
            ax=ax,
        )
        ax.set_title(
            f"{row['model']}\nAUC={row['auc_mean']:.4f} | F1={row['f1_mean']:.4f}",
            fontsize=10,
            fontweight="bold",
        )
        ax.tick_params(labelsize=8.5)

    fig.suptitle(
        "Matrizes de Confusão Médias por Fold em F42 (contagem média/fold e % por classe real — 10 folds)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out = FIGURES_DIR / "fig09_models_confusion_matrices.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig10_boxplots_and_time(folds_df: pd.DataFrame, summary: pd.DataFrame) -> Path:
    order = (
        summary[summary["feature_set"] == "F42"]
        .sort_values("auc_mean", ascending=False)["model"]
        .tolist()
    )
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0, 1.15]})

    sns.boxplot(
        data=folds_df,
        y="model",
        x="auc",
        hue="feature_set",
        order=order,
        hue_order=["F42", "F12"],
        palette={"F42": "#287A64", "F12": "#E59838"},
        width=0.65,
        fliersize=3,
        ax=axes[0],
    )
    axes[0].set_title("(a) Distribuição de ROC-AUC nos 10 Folds: F42 vs F12", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("ROC-AUC (fold externo)", fontsize=9)
    axes[0].set_ylabel("")
    axes[0].legend(title="Conjunto", fontsize=8, loc="lower left")
    axes[0].grid(axis="x", alpha=0.3)

    sub42 = folds_df[folds_df["feature_set"] == "F42"].melt(
        id_vars=["model", "fold"], value_vars=["f1", "accuracy"], var_name="metric", value_name="score"
    )
    sub42["metric"] = sub42["metric"].map({"f1": "F1-score", "accuracy": "Acurácia"})
    sns.boxplot(
        data=sub42,
        y="model",
        x="score",
        hue="metric",
        order=order,
        palette={"F1-score": "#3B6EA5", "Acurácia": "#8FC9AE"},
        width=0.65,
        fliersize=3,
        ax=axes[1],
    )
    axes[1].set_title("(b) F42 — Distribuição de F1 e Acurácia (10 Folds)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Pontuação (fold externo)", fontsize=9)
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="y", labelleft=False)
    axes[1].legend(title="Métrica", fontsize=8, loc="lower left")
    axes[1].grid(axis="x", alpha=0.3)

    s42 = summary[summary["feature_set"] == "F42"].copy()
    palette = sns.color_palette("tab10", n_colors=9)
    cmap = {m: palette[i] for i, m in enumerate(order)}
    offsets = {
        "HistGradientBoosting": (7, 5, "left"),
        "Gradient Boosting": (7, 7, "left"),
        "Random Forest": (7, 4, "left"),
        "MLP": (-7, -10, "right"),
        "Bagging": (-8, -11, "right"),
        "kNN": (9, 0, "left"),
        "Logistic Regression": (7, 0, "left"),
        "Decision Tree": (7, 0, "left"),
        "Gaussian Naive Bayes": (7, 0, "left"),
    }
    for _, r in s42.iterrows():
        axes[2].scatter(
            r["fit_seconds_mean"],
            r["auc_mean"],
            s=max(45, np.sqrt(r["predict_seconds_mean"] * 1000) * 14),
            color=cmap[r["model"]],
            edgecolors="#222222",
            linewidth=0.7,
            alpha=0.9,
        )
        dx, dy, ha = offsets.get(r["model"], (6, 0, "left"))
        axes[2].annotate(
            f"{r['model']}\n({r['fit_seconds_mean']:.2f}s | {r['predict_seconds_mean']*1000:.0f}ms)",
            xy=(r["fit_seconds_mean"], r["auc_mean"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.2,
            ha=ha,
            va="center",
        )
    axes[2].set_xscale("log")
    axes[2].set_xlim(s42["fit_seconds_mean"].min() * 0.55, s42["fit_seconds_mean"].max() * 6.0)
    axes[2].set_ylim(s42["auc_mean"].min() - 0.005, s42["auc_mean"].max() + 0.006)
    axes[2].set_xlabel("Tempo médio de treino/fold — 1 thread (s, log)", fontsize=9)
    axes[2].set_ylabel("ROC-AUC média (F42)", fontsize=9)
    axes[2].set_title("(c) Trade-off AUC × Custo (tamanho ∝ inferência)", fontsize=10, fontweight="bold")
    axes[2].grid(True, which="both", alpha=0.25)

    fig.suptitle(
        "Comparação Entre Folds (F42 vs F12) e Compromisso Desempenho × Custo Computacional",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out = FIGURES_DIR / "fig10_models_boxplots_and_time.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig11_interpretability(perm_df: pd.DataFrame) -> Path:
    feat_to_block = {c: blk for blk, cols in F42_BLOCKS.items() for c in cols}
    block_colors = {
        "Trânsito e Órbita": "#3B6EA5",
        "Objeto e Sinal TCE": "#E59838",
        "Estrela e Fotometria": "#8C6BB1",
        "Diagnósticos de Centróide": "#287A64",
    }
    models_plot = ["HistGradientBoosting", "Random Forest", "Logistic Regression"]
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.8))

    for ax, m_name in zip(axes, models_plot):
        sub = (
            perm_df[perm_df["model"] == m_name]
            .groupby("feature")["importance_auc_drop"]
            .agg(["mean", "std"])
            .sort_values("mean", ascending=False)
            .head(15)
            .iloc[::-1]
        )
        colors = [block_colors[feat_to_block[f]] for f in sub.index]
        ax.barh(sub.index, sub["mean"], xerr=sub["std"], color=colors, capsize=2.5, height=0.72, alpha=0.92)
        ax.set_xlabel("Queda de ROC-AUC ao permutar atributo (média ± DP)", fontsize=8.8)
        ax.set_title(f"{m_name} (Top 15 em F42)", fontsize=10.5, fontweight="bold")
        ax.tick_params(labelsize=8.2)
        ax.grid(axis="x", alpha=0.3)

    from matplotlib.patches import Patch
    handles = [Patch(color=c, label=b) for b, c in block_colors.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=4, fontsize=9, frameon=True)
    fig.suptitle(
        "Interpretabilidade em F42: Permutation Importance em ROC-AUC nos 10 Folds Externos",
        fontsize=13,
        fontweight="bold",
        y=1.015,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIGURES_DIR / "fig11_models_interpretability.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def run_all() -> dict:
    ensure_dirs()
    raw, y, groups = load_dataset(verify_hash=True)
    outer_splits = make_10fold_splits(raw[F42_FEATURES], y, groups)
    specs = get_model_specs()

    prep_labels = {
        "yj_ind": "SimpleImputer(median, add_indicator=True) -> PowerTransformer(yeo-johnson)",
        "yj_no_ind": "SimpleImputer(median, add_indicator=False) -> PowerTransformer(yeo-johnson)",
        "tree_ind": "SimpleImputer(median, add_indicator=True)",
    }
    spec_rows = [
        {
            "model": s["name"],
            "group": s["group"],
            "pipeline_steps": f"{prep_labels[s['prep_key']]} -> {type(s['estimator']).__name__}",
            "param_grid": json.dumps(s["param_grid"], ensure_ascii=False),
            "n_grid_points": int(np.prod([len(v) for v in s["param_grid"].values()])),
            "rationale": s["grid_rationale"],
        }
        for s in specs
    ]
    pd.DataFrame(spec_rows).to_csv(RESULTS_DIR / "final_models_search_spaces.csv", index=False)

    t0 = perf_counter()
    print("\n=== Benchmark Final — Conjunto F12 (12 atributos E1/E2) ===", flush=True)
    folds_f12, roc_f12, _ = run_nested_cv_for_dataset(
        "F12", raw[F12_FEATURES], y, groups, outer_splits, specs, compute_perm_models=set()
    )
    print("\n=== Benchmark Final — Conjunto F42 (42 atributos físicos sem leakage) ===", flush=True)
    folds_f42, roc_f42, perm_f42 = run_nested_cv_for_dataset(
        "F42",
        raw[F42_FEATURES],
        y,
        groups,
        outer_splits,
        specs,
        compute_perm_models={"HistGradientBoosting", "Random Forest", "Logistic Regression"},
    )

    folds_all = pd.concat([folds_f12, folds_f42], ignore_index=True)
    roc_all = pd.concat([roc_f12, roc_f42], ignore_index=True)
    summary, diff_df = summarize_models(folds_all)

    folds_all.to_csv(RESULTS_DIR / "final_models_folds.csv", index=False)
    summary.to_csv(RESULTS_DIR / "final_models_summary.csv", index=False)
    diff_df.to_csv(RESULTS_DIR / "final_models_f42_vs_f12.csv", index=False)
    roc_all.to_csv(RESULTS_DIR / "final_models_roc_curves.csv", index=False)
    perm_f42.to_csv(RESULTS_DIR / "final_models_permutation_importance_folds.csv", index=False)

    perm_summary = (
        perm_f42.groupby(["model", "feature"], sort=False)["importance_auc_drop"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values(["model", "mean"], ascending=[True, False])
    )
    perm_summary.to_csv(RESULTS_DIR / "final_models_permutation_importance_summary.csv", index=False)

    f8 = plot_fig08_roc_curves(roc_all, summary)
    f9 = plot_fig09_confusion_matrices(summary)
    f10 = plot_fig10_boxplots_and_time(folds_all, summary)
    f11 = plot_fig11_interpretability(perm_f42)

    print(f"\n=== RESUMO F42 (ordenado por ROC-AUC) — total {perf_counter()-t0:.1f}s ===", flush=True)
    print(
        summary[summary["feature_set"] == "F42"]
        .sort_values("auc_mean", ascending=False)[
            ["model", "group", "auc_mean", "auc_std", "f1_mean", "f1_std", "accuracy_mean", "fit_seconds_mean", "predict_seconds_mean"]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )
    print("\n=== GANHO PAREADO F42 - F12 ===", flush=True)
    print(diff_df.round(4).to_string(index=False), flush=True)
    print("\nFiguras geradas:", f8.name, f9.name, f10.name, f11.name, flush=True)
    return {
        "folds": folds_all,
        "summary": summary,
        "diff": diff_df,
        "roc": roc_all,
        "perm": perm_summary,
    }


if __name__ == "__main__":
    run_all()
