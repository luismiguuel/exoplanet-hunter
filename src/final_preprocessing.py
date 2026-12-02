"""Etapa 2 — Estudo ampliado de pré-processamento e interações (10-fold StratifiedGroupKFold).

Sana rigorosamente as 5 críticas da Entrega 2:
  2A. Investigação do "empate" entre imputações (análise global vs subconjunto com NaN,
      MissingIndicator, KNNImputer escalado antes e IterativeImputer).
  2B. Varredura empírica de k na seleção de atributos (F12 e F42; f_classif bruto vs
      Yeo-Johnson, mutual_info e seleção embarcada RF).
  2C. Ampliação do espaço de combinações e interações (escala/transformação × redução,
      encoding de categóricas, checagem empírica de balanceamento e interação com 6 famílias).
  2D. Curvas de sensibilidade do número de vizinhos k (KNeighborsClassifier e KNNImputer),
      evidenciando compromisso viés-variância.
"""
from __future__ import annotations

import os
import sys
import warnings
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
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier

from src.final_config import (
    CATEGORICAL_CONTEXT_FEATURES,
    F12_FEATURES,
    F42_FEATURES,
    FIGURES_DIR,
    RESULTS_DIR,
    SEED,
    ensure_dirs,
    load_dataset,
    make_10fold_splits,
)

sns.set_theme(style="whitegrid", context="paper")
N_JOBS = min(8, os.cpu_count() or 4)


def _eval_binary(y_true, y_pred, y_prob) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else np.nan,
    }


def _oversample_train(X_tr: pd.DataFrame, y_tr: pd.Series, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """Random oversampling exato 50/50 aplicado exclusivamente no fold de treino."""
    rng = np.random.RandomState(seed)
    idx0 = np.where(y_tr.to_numpy() == 0)[0]
    idx1 = np.where(y_tr.to_numpy() == 1)[0]
    n_max = max(len(idx0), len(idx1))
    if len(idx0) < n_max:
        extra = rng.choice(idx0, size=n_max - len(idx0), replace=True)
        idx_all = np.concatenate([np.arange(len(y_tr)), extra])
    elif len(idx1) < n_max:
        extra = rng.choice(idx1, size=n_max - len(idx1), replace=True)
        idx_all = np.concatenate([np.arange(len(y_tr)), extra])
    else:
        idx_all = np.arange(len(y_tr))
    return X_tr.iloc[idx_all], y_tr.iloc[idx_all]


# ---------------------------------------------------------------------------
# EXP 2A: INVESTIGAÇÃO DO EMPATE ENTRE IMPUTAÇÕES
# ---------------------------------------------------------------------------
def _make_imputation_pipelines() -> dict[str, Pipeline]:
    return {
        "mean + Robust": Pipeline(
            [
                ("imp", SimpleImputer(strategy="mean")),
                ("scale", RobustScaler()),
            ]
        ),
        "median + Robust": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("scale", RobustScaler()),
            ]
        ),
        "median+MissingInd + Robust": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", RobustScaler()),
            ]
        ),
        "Robust -> KNNImputer(7)": Pipeline(
            [
                ("scale", RobustScaler()),
                ("imp", KNNImputer(n_neighbors=7, weights="distance")),
            ]
        ),
        "Robust -> IterativeImputer": Pipeline(
            [
                ("scale", RobustScaler()),
                (
                    "imp",
                    IterativeImputer(
                        estimator=Ridge(alpha=1.0),
                        n_nearest_features=12,
                        random_state=SEED,
                        max_iter=8,
                        initial_strategy="median",
                    ),
                ),
            ]
        ),
        "mean + YeoJohnson": Pipeline(
            [
                ("imp", SimpleImputer(strategy="mean")),
                ("scale", PowerTransformer(method="yeo-johnson")),
            ]
        ),
        "median + YeoJohnson": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("scale", PowerTransformer(method="yeo-johnson")),
            ]
        ),
        "median+MissingInd + YeoJohnson": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", PowerTransformer(method="yeo-johnson")),
            ]
        ),
        "YeoJohnson -> KNNImputer(7)": Pipeline(
            [
                ("scale", PowerTransformer(method="yeo-johnson")),
                ("imp", KNNImputer(n_neighbors=7, weights="distance")),
            ]
        ),
    }


def _eval_imputation_fold_job(
    fset_name: str,
    prep_name: str,
    fold: int,
    tr: np.ndarray,
    te: np.ndarray,
    X: pd.DataFrame,
    y: pd.Series,
) -> list[dict]:
    warnings.filterwarnings("ignore")
    prep = clone(_make_imputation_pipelines()[prep_name])
    has_nan = X.isna().any(axis=1).to_numpy()
    te_nan = has_nan[te]

    t_prep0 = perf_counter()
    X_tr_t = prep.fit_transform(X.iloc[tr])
    X_te_t = prep.transform(X.iloc[te])
    prep_s = perf_counter() - t_prep0

    y_tr = y.iloc[tr].to_numpy()
    y_te = y.iloc[te].to_numpy()

    center = np.median(X_te_t[~te_nan], axis=0)
    dist_nan = float(np.mean(np.linalg.norm(X_te_t[te_nan] - center, axis=1))) if te_nan.sum() > 0 else np.nan
    dist_comp = float(np.mean(np.linalg.norm(X_te_t[~te_nan] - center, axis=1)))

    models = {
        "kNN(k=7)": KNeighborsClassifier(n_neighbors=7, weights="uniform", metric="minkowski", p=2),
        "LogReg": LogisticRegression(max_iter=1000, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
    }

    rows = []
    for model_name, clf in models.items():
        t0 = perf_counter()
        clf.fit(X_tr_t, y_tr)
        fit_s = prep_s + (perf_counter() - t0)
        y_pred = clf.predict(X_te_t)
        y_prob = clf.predict_proba(X_te_t)[:, 1]

        m_all = _eval_binary(y_te, y_pred, y_prob)
        m_comp = _eval_binary(y_te[~te_nan], y_pred[~te_nan], y_prob[~te_nan])
        m_nan = _eval_binary(y_te[te_nan], y_pred[te_nan], y_prob[te_nan]) if te_nan.sum() > 0 else {
            k: np.nan for k in m_all
        }
        rows.append(
            {
                "feature_set": fset_name,
                "imputation_pipeline": prep_name,
                "model": model_name,
                "fold": fold,
                "n_test_nan": int(te_nan.sum()),
                "f1_all": m_all["f1"],
                "auc_all": m_all["auc"],
                "acc_all": m_all["accuracy"],
                "f1_complete": m_comp["f1"],
                "auc_complete": m_comp["auc"],
                "acc_complete": m_comp["accuracy"],
                "f1_nan_only": m_nan["f1"],
                "auc_nan_only": m_nan["auc"],
                "acc_nan_only": m_nan["accuracy"],
                "fp_recall_nan_only": float(np.mean(y_pred[te_nan & (y_te == 0)] == 0))
                if (te_nan & (y_te == 0)).sum() > 0
                else np.nan,
                "dist_nan_to_center": dist_nan,
                "dist_comp_to_center": dist_comp,
                "prep_seconds": prep_s,
                "fit_seconds": fit_s,
            }
        )
    return rows


def run_exp2a_imputation(raw: pd.DataFrame, y: pd.Series, splits: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = perf_counter()
    print("\n[Exp 2A] Investigação do empate entre imputações (F12 e F42, 10-fold)...", flush=True)
    prep_names = list(_make_imputation_pipelines().keys())
    datasets = {"F12": raw[F12_FEATURES], "F42": raw[F42_FEATURES]}
    jobs = [
        (fs, pn, fold, tr, te)
        for fs in ["F12", "F42"]
        for pn in prep_names
        for fold, (tr, te) in enumerate(splits, 1)
    ]
    nested = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_imputation_fold_job)(fs, pn, fold, tr, te, datasets[fs], y) for fs, pn, fold, tr, te in jobs
    )
    folds_df = pd.DataFrame([r for sub in nested for r in sub])
    summary = (
        folds_df.groupby(["feature_set", "model", "imputation_pipeline"], sort=False)
        .agg(
            f1_all_mean=("f1_all", "mean"),
            f1_all_std=("f1_all", "std"),
            auc_all_mean=("auc_all", "mean"),
            auc_all_std=("auc_all", "std"),
            acc_all_mean=("acc_all", "mean"),
            acc_complete_mean=("acc_complete", "mean"),
            acc_nan_only_mean=("acc_nan_only", "mean"),
            acc_nan_only_std=("acc_nan_only", "std"),
            f1_nan_only_mean=("f1_nan_only", "mean"),
            auc_nan_only_mean=("auc_nan_only", "mean"),
            fp_recall_nan_only_mean=("fp_recall_nan_only", "mean"),
            dist_nan_mean=("dist_nan_to_center", "mean"),
            dist_comp_mean=("dist_comp_to_center", "mean"),
            prep_seconds_mean=("prep_seconds", "mean"),
            fit_seconds_mean=("fit_seconds", "mean"),
        )
        .reset_index()
    )
    folds_df.to_csv(RESULTS_DIR / "final_prep_imputation_folds.csv", index=False)
    summary.to_csv(RESULTS_DIR / "final_prep_imputation_summary.csv", index=False)
    print(f"  -> Exp 2A concluído em {perf_counter()-t0:.1f}s.", flush=True)
    print(
        summary[(summary["feature_set"] == "F12") & (summary["model"] == "kNN(k=7)")][
            ["imputation_pipeline", "f1_all_mean", "auc_all_mean", "acc_complete_mean", "acc_nan_only_mean", "fp_recall_nan_only_mean", "dist_nan_mean"]
        ].round(4).to_string(index=False),
        flush=True,
    )
    return folds_df, summary


# ---------------------------------------------------------------------------
# EXP 2B: VARREDURA EMPÍRICA DE k NA SELEÇÃO DE ATRIBUTOS
# ---------------------------------------------------------------------------
def _eval_selection_fold_job(
    fset_name: str,
    fold: int,
    tr: np.ndarray,
    te: np.ndarray,
    k_list: list[int],
    model_names: list[str],
    X: pd.DataFrame,
    y: pd.Series,
) -> list[dict]:
    warnings.filterwarnings("ignore")
    X_tr_raw, y_tr = X.iloc[tr], y.iloc[tr].to_numpy()
    X_te_raw, y_te = X.iloc[te], y.iloc[te].to_numpy()

    imp = SimpleImputer(strategy="median")
    X_tr_imp = imp.fit_transform(X_tr_raw)
    X_te_imp = imp.transform(X_te_raw)

    rob = RobustScaler()
    X_tr_rob = rob.fit_transform(X_tr_imp)
    X_te_rob = rob.transform(X_te_imp)

    yj = PowerTransformer(method="yeo-johnson")
    X_tr_yj = yj.fit_transform(X_tr_imp)
    X_te_yj = yj.transform(X_te_imp)

    f_raw, _ = f_classif(X_tr_rob, y_tr)
    f_yj, _ = f_classif(X_tr_yj, y_tr)
    mi_yj = mutual_info_classif(X_tr_yj, y_tr, random_state=SEED + fold)
    rf_sel = RandomForestClassifier(n_estimators=200, random_state=SEED + fold, n_jobs=1).fit(X_tr_yj, y_tr)
    rf_imp = rf_sel.feature_importances_

    selector_packs = {
        "f_classif_raw_robust": (np.nan_to_num(f_raw, nan=0.0), X_tr_rob, X_te_rob),
        "f_classif_yeojohnson": (np.nan_to_num(f_yj, nan=0.0), X_tr_yj, X_te_yj),
        "mutual_info_yeojohnson": (mi_yj, X_tr_yj, X_te_yj),
        "rf_importance_yeojohnson": (rf_imp, X_tr_yj, X_te_yj),
    }

    rows = []
    for sel_name, (scores, Xtr, Xte) in selector_packs.items():
        order = np.argsort(scores)[::-1]
        for k in k_list:
            sel_idx = order[:k]
            for mn in model_names:
                if mn == "kNN(k=7)":
                    clf = KNeighborsClassifier(n_neighbors=7, weights="uniform", p=2)
                elif mn == "kNN(k=15)":
                    clf = KNeighborsClassifier(n_neighbors=15, weights="distance", p=1)
                elif mn == "LogReg":
                    clf = LogisticRegression(max_iter=1000, random_state=SEED)
                elif mn == "RandomForest":
                    clf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1)
                else:
                    raise ValueError(mn)
                t0 = perf_counter()
                clf.fit(Xtr[:, sel_idx], y_tr)
                fit_s = perf_counter() - t0
                y_pred = clf.predict(Xte[:, sel_idx])
                y_prob = clf.predict_proba(Xte[:, sel_idx])[:, 1]
                m = _eval_binary(y_te, y_pred, y_prob)
                rows.append(
                    {
                        "feature_set": fset_name,
                        "selector": sel_name,
                        "model": mn,
                        "k": k,
                        "fold": fold,
                        "f1": m["f1"],
                        "auc": m["auc"],
                        "accuracy": m["accuracy"],
                        "fit_seconds": fit_s,
                    }
                )
    return rows


def run_exp2b_selection_k(raw: pd.DataFrame, y: pd.Series, splits: list) -> pd.DataFrame:
    t0 = perf_counter()
    print("\n[Exp 2B] Varredura empírica de k na seleção de atributos (F12 e F42, 10-fold)...", flush=True)
    jobs = []
    for fold, (tr, te) in enumerate(splits, 1):
        jobs.append(("F12", fold, tr, te, [2, 4, 6, 8, 10, 12], ["kNN(k=7)"], raw[F12_FEATURES]))
        jobs.append(
            ("F42", fold, tr, te, [4, 8, 12, 16, 20, 25, 30, 36, 42], ["kNN(k=15)", "LogReg", "RandomForest"], raw[F42_FEATURES])
        )
    nested = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_selection_fold_job)(fs, fold, tr, te, kl, mns, Xdf, y)
        for fs, fold, tr, te, kl, mns, Xdf in jobs
    )
    folds_df = pd.DataFrame([r for sub in nested for r in sub])
    summary = (
        folds_df.groupby(["feature_set", "model", "selector", "k"], sort=False)
        .agg(
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            acc_mean=("accuracy", "mean"),
            acc_std=("accuracy", "std"),
            fit_seconds_mean=("fit_seconds", "mean"),
        )
        .reset_index()
    )
    folds_df.to_csv(RESULTS_DIR / "final_prep_selection_k_folds.csv", index=False)
    summary.to_csv(RESULTS_DIR / "final_prep_selection_k_summary.csv", index=False)
    print(f"  -> Exp 2B concluído em {perf_counter()-t0:.1f}s.", flush=True)
    best = summary.sort_values("auc_mean", ascending=False).groupby(["feature_set", "model", "selector"]).first().reset_index()
    print(best[["feature_set", "model", "selector", "k", "auc_mean", "f1_mean"]].round(4).to_string(index=False), flush=True)
    return summary


# ---------------------------------------------------------------------------
# EXP 2C: GRADE AMPLIADA E INTERAÇÕES (ESCALA × REDUÇÃO e PIPELINE × MODELO)
# ---------------------------------------------------------------------------
def _eval_scale_reduction_fold_job(
    fset_name: str,
    scale_name: str,
    fold: int,
    tr: np.ndarray,
    te: np.ndarray,
    X: pd.DataFrame,
    y: pd.Series,
) -> list[dict]:
    warnings.filterwarnings("ignore")
    scalers = {
        "none": None,
        "minmax": MinMaxScaler(),
        "standard": StandardScaler(),
        "robust": RobustScaler(),
        "yeojohnson": PowerTransformer(method="yeo-johnson"),
        "quantile_norm": QuantileTransformer(output_distribution="normal", random_state=SEED),
    }
    imp = SimpleImputer(strategy="median", add_indicator=True)
    X_tr = imp.fit_transform(X.iloc[tr])
    X_te = imp.transform(X.iloc[te])
    if scalers[scale_name] is not None:
        sc = clone(scalers[scale_name])
        X_tr = sc.fit_transform(X_tr)
        X_te = sc.transform(X_te)

    y_tr, y_te = y.iloc[tr].to_numpy(), y.iloc[te].to_numpy()
    k_sel = 8 if fset_name == "F12" else 20
    mi_scores = mutual_info_classif(X_tr, y_tr, random_state=SEED + fold)
    mi_idx = np.argsort(mi_scores)[::-1][:k_sel]

    rows = []
    for red_name in ["none", "pca90", "pca95", "lda", "kbest_mi"]:
        t0 = perf_counter()
        if red_name == "none":
            Xr_tr, Xr_te = X_tr, X_te
        elif red_name == "pca90":
            pca = PCA(n_components=0.90, svd_solver="full")
            Xr_tr, Xr_te = pca.fit_transform(X_tr), pca.transform(X_te)
        elif red_name == "pca95":
            pca = PCA(n_components=0.95, svd_solver="full")
            Xr_tr, Xr_te = pca.fit_transform(X_tr), pca.transform(X_te)
        elif red_name == "lda":
            lda = LinearDiscriminantAnalysis(n_components=1)
            Xr_tr, Xr_te = lda.fit_transform(X_tr, y_tr), lda.transform(X_te)
        elif red_name == "kbest_mi":
            Xr_tr, Xr_te = X_tr[:, mi_idx], X_te[:, mi_idx]
        else:
            raise ValueError(red_name)

        clf = KNeighborsClassifier(n_neighbors=7, weights="uniform", metric="minkowski", p=2)
        clf.fit(Xr_tr, y_tr)
        fit_s = perf_counter() - t0
        y_pred = clf.predict(Xr_te)
        y_prob = clf.predict_proba(Xr_te)[:, 1]
        m = _eval_binary(y_te, y_pred, y_prob)
        rows.append(
            {
                "feature_set": fset_name,
                "scale": scale_name,
                "reduction": red_name,
                "fold": fold,
                "n_features_after": int(Xr_tr.shape[1]),
                "f1": m["f1"],
                "auc": m["auc"],
                "accuracy": m["accuracy"],
                "fit_seconds": fit_s,
            }
        )
    return rows


def _eval_family_pipeline_fold_job(
    pipe_name: str,
    fold: int,
    tr: np.ndarray,
    te: np.ndarray,
    raw: pd.DataFrame,
    y: pd.Series,
) -> list[dict]:
    warnings.filterwarnings("ignore")
    use_cat = pipe_name == "P6: YJ+MissInd + OneHot(cat)"
    use_bal = pipe_name == "P7: YJ+MissInd + Oversample50/50"
    X_use = raw[F42_FEATURES + CATEGORICAL_CONTEXT_FEATURES] if use_cat else raw[F42_FEATURES]
    X_tr, y_tr = X_use.iloc[tr], y.iloc[tr]
    X_te, y_te = X_use.iloc[te], y.iloc[te]
    if use_bal:
        X_tr, y_tr = _oversample_train(X_tr, y_tr, SEED + fold)

    if pipe_name == "P0: Mediana (sem escala)":
        prep = Pipeline([("imp", SimpleImputer(strategy="median"))])
    elif pipe_name == "P1: Mediana + Standard":
        prep = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    elif pipe_name == "P2: Mediana + Robust":
        prep = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler())])
    elif pipe_name in ("P3: Med+MissInd + YeoJohnson", "P7: YJ+MissInd + Oversample50/50"):
        prep = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("sc", PowerTransformer(method="yeo-johnson")),
            ]
        )
    elif pipe_name == "P4: YJ+MissInd + PCA(95%)":
        prep = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("sc", PowerTransformer(method="yeo-johnson")),
                ("pca", PCA(n_components=0.95, svd_solver="full")),
            ]
        )
    elif pipe_name == "P5: YJ+MissInd + SelectKBest(MI,20)":
        prep = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("sc", PowerTransformer(method="yeo-johnson")),
                ("sel", SelectKBest(score_func=lambda Xm, ym: mutual_info_classif(Xm, ym, random_state=SEED + fold), k=20)),
            ]
        )
    elif pipe_name == "P6: YJ+MissInd + OneHot(cat)":
        num_pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("sc", PowerTransformer(method="yeo-johnson")),
            ]
        )
        cat_pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        prep = ColumnTransformer([("num", num_pipe, F42_FEATURES), ("cat", cat_pipe, CATEGORICAL_CONTEXT_FEATURES)])
    else:
        raise ValueError(pipe_name)

    t_p0 = perf_counter()
    X_tr_p = prep.fit_transform(X_tr, y_tr)
    X_te_p = prep.transform(X_te)
    prep_s = perf_counter() - t_p0
    y_tr_np, y_te_np = y_tr.to_numpy(), y_te.to_numpy()

    models = {
        "kNN": KNeighborsClassifier(n_neighbors=15, weights="distance", p=1),
        "LogReg": LogisticRegression(max_iter=1000, random_state=SEED),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, early_stopping=True, random_state=SEED),
        "GaussianNB": GaussianNB(),
        "DecisionTree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=10, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
    }

    rows = []
    for mn, clf in models.items():
        t0 = perf_counter()
        clf.fit(X_tr_p, y_tr_np)
        fit_s = prep_s + (perf_counter() - t0)
        y_pred = clf.predict(X_te_p)
        y_prob = clf.predict_proba(X_te_p)[:, 1]
        m = _eval_binary(y_te_np, y_pred, y_prob)
        rows.append(
            {
                "pipeline": pipe_name,
                "model": mn,
                "fold": fold,
                "f1": m["f1"],
                "auc": m["auc"],
                "accuracy": m["accuracy"],
                "fit_seconds": fit_s,
            }
        )
    return rows


def run_exp2c_interactions(raw: pd.DataFrame, y: pd.Series, splits: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = perf_counter()
    print("\n[Exp 2C] Grade ampliada (30 comb. × 2 conjuntos) e interação Pipeline × 6 Famílias (F42)...", flush=True)
    scales = ["none", "minmax", "standard", "robust", "yeojohnson", "quantile_norm"]
    dsets = {"F12": raw[F12_FEATURES], "F42": raw[F42_FEATURES]}
    jobs_sr = [
        (fs, sc, fold, tr, te)
        for fs in ["F12", "F42"]
        for sc in scales
        for fold, (tr, te) in enumerate(splits, 1)
    ]
    nested_sr = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_scale_reduction_fold_job)(fs, sc, fold, tr, te, dsets[fs], y) for fs, sc, fold, tr, te in jobs_sr
    )
    sr_folds = pd.DataFrame([r for sub in nested_sr for r in sub])
    sr_summary = (
        sr_folds.groupby(["feature_set", "scale", "reduction"], sort=False)
        .agg(
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            acc_mean=("accuracy", "mean"),
            n_feat_min=("n_features_after", "min"),
            n_feat_max=("n_features_after", "max"),
            fit_seconds_mean=("fit_seconds", "mean"),
        )
        .reset_index()
    )
    sr_summary.to_csv(RESULTS_DIR / "final_prep_scale_reduction_grid.csv", index=False)

    pipe_names = [
        "P0: Mediana (sem escala)",
        "P1: Mediana + Standard",
        "P2: Mediana + Robust",
        "P3: Med+MissInd + YeoJohnson",
        "P4: YJ+MissInd + PCA(95%)",
        "P5: YJ+MissInd + SelectKBest(MI,20)",
        "P6: YJ+MissInd + OneHot(cat)",
        "P7: YJ+MissInd + Oversample50/50",
    ]
    model_names = ["kNN", "LogReg", "MLP", "GaussianNB", "DecisionTree", "RandomForest"]
    jobs_fm = [(pn, fold, tr, te) for pn in pipe_names for fold, (tr, te) in enumerate(splits, 1)]
    nested_fm = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_family_pipeline_fold_job)(pn, fold, tr, te, raw, y) for pn, fold, tr, te in jobs_fm
    )
    fm_folds = pd.DataFrame([r for sub in nested_fm for r in sub])
    fm_summary = (
        fm_folds.groupby(["pipeline", "model"], sort=False)
        .agg(
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            acc_mean=("accuracy", "mean"),
            fit_seconds_mean=("fit_seconds", "mean"),
        )
        .reset_index()
    )
    fm_summary.to_csv(RESULTS_DIR / "final_prep_family_interactions.csv", index=False)
    print(f"  -> Exp 2C concluído em {perf_counter()-t0:.1f}s.", flush=True)
    print(
        fm_summary.pivot(index="pipeline", columns="model", values="auc_mean").loc[pipe_names, model_names].round(4).to_string(),
        flush=True,
    )
    return sr_summary, fm_summary


# ---------------------------------------------------------------------------
# EXP 2D: SENSIBILIDADE DO NÚMERO DE VIZINHOS (kNN e KNNImputer)
# ---------------------------------------------------------------------------
def _eval_knn_fold_job(fset_name: str, fold: int, tr: np.ndarray, te: np.ndarray, X: pd.DataFrame, y: pd.Series) -> list[dict]:
    warnings.filterwarnings("ignore")
    k_values = [1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51]
    prep = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", PowerTransformer(method="yeo-johnson")),
        ]
    )
    X_tr = prep.fit_transform(X.iloc[tr])
    X_te = prep.transform(X.iloc[te])
    y_tr, y_te = y.iloc[tr].to_numpy(), y.iloc[te].to_numpy()
    rows = []
    for p_val in [1, 2]:
        metric_lbl = "Manhattan (p=1)" if p_val == 1 else "Euclidiana (p=2)"
        for weights in ["uniform", "distance"]:
            for k in k_values:
                clf = KNeighborsClassifier(n_neighbors=k, weights=weights, metric="minkowski", p=p_val)
                clf.fit(X_tr, y_tr)
                tr_pred = clf.predict(X_tr)
                tr_prob = clf.predict_proba(X_tr)[:, 1]
                te_pred = clf.predict(X_te)
                te_prob = clf.predict_proba(X_te)[:, 1]
                m_tr = _eval_binary(y_tr, tr_pred, tr_prob)
                m_te = _eval_binary(y_te, te_pred, te_prob)
                rows.append(
                    {
                        "feature_set": fset_name,
                        "metric": metric_lbl,
                        "weights": weights,
                        "k": k,
                        "fold": fold,
                        "train_f1": m_tr["f1"],
                        "train_auc": m_tr["auc"],
                        "val_f1": m_te["f1"],
                        "val_auc": m_te["auc"],
                        "val_acc": m_te["accuracy"],
                    }
                )
    return rows


def _eval_knnimputer_fold_job(fset_name: str, fold: int, tr: np.ndarray, te: np.ndarray, X: pd.DataFrame, y: pd.Series) -> list[dict]:
    warnings.filterwarnings("ignore")
    has_nan = X.isna().any(axis=1).to_numpy()
    te_nan = has_nan[te]
    sc = PowerTransformer(method="yeo-johnson")
    X_tr_sc = sc.fit_transform(X.iloc[tr])
    X_te_sc = sc.transform(X.iloc[te])
    y_tr, y_te = y.iloc[tr].to_numpy(), y.iloc[te].to_numpy()

    rows = []
    for weights in ["uniform", "distance"]:
        for k_imp in [3, 5, 7, 11, 15]:
            t0 = perf_counter()
            imp = KNNImputer(n_neighbors=k_imp, weights=weights)
            X_tr_i = imp.fit_transform(X_tr_sc)
            X_te_i = imp.transform(X_te_sc)
            clf = KNeighborsClassifier(n_neighbors=15, weights="distance", p=1)
            clf.fit(X_tr_i, y_tr)
            fit_s = perf_counter() - t0
            y_pred = clf.predict(X_te_i)
            y_prob = clf.predict_proba(X_te_i)[:, 1]
            m_all = _eval_binary(y_te, y_pred, y_prob)
            m_nan = _eval_binary(y_te[te_nan], y_pred[te_nan], y_prob[te_nan]) if te_nan.sum() > 0 else {
                "f1": np.nan,
                "auc": np.nan,
                "accuracy": np.nan,
            }
            rows.append(
                {
                    "feature_set": fset_name,
                    "k_imputer": k_imp,
                    "weights": weights,
                    "fold": fold,
                    "f1_all": m_all["f1"],
                    "auc_all": m_all["auc"],
                    "acc_nan_only": m_nan["accuracy"],
                    "auc_nan_only": m_nan["auc"],
                    "fit_seconds": fit_s,
                }
            )
    return rows


def run_exp2d_neighbors(raw: pd.DataFrame, y: pd.Series, splits: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = perf_counter()
    print("\n[Exp 2D] Sensibilidade de k vizinhos (KNeighborsClassifier e KNNImputer, 10-fold)...", flush=True)
    dsets = {"F12": raw[F12_FEATURES], "F42": raw[F42_FEATURES]}
    jobs = [(fs, fold, tr, te) for fs in ["F12", "F42"] for fold, (tr, te) in enumerate(splits, 1)]
    nested_knn = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_knn_fold_job)(fs, fold, tr, te, dsets[fs], y) for fs, fold, tr, te in jobs
    )
    knn_folds = pd.DataFrame([r for sub in nested_knn for r in sub])
    knn_sum = (
        knn_folds.groupby(["feature_set", "metric", "weights", "k"], sort=False)
        .agg(
            train_f1_mean=("train_f1", "mean"),
            train_auc_mean=("train_auc", "mean"),
            val_f1_mean=("val_f1", "mean"),
            val_f1_std=("val_f1", "std"),
            val_auc_mean=("val_auc", "mean"),
            val_auc_std=("val_auc", "std"),
            val_acc_mean=("val_acc", "mean"),
        )
        .reset_index()
    )
    knn_sum.to_csv(RESULTS_DIR / "final_prep_knn_sensitivity.csv", index=False)

    nested_imp = Parallel(n_jobs=N_JOBS)(
        delayed(_eval_knnimputer_fold_job)(fs, fold, tr, te, dsets[fs], y) for fs, fold, tr, te in jobs
    )
    imp_folds = pd.DataFrame([r for sub in nested_imp for r in sub])
    imp_sum = (
        imp_folds.groupby(["feature_set", "weights", "k_imputer"], sort=False)
        .agg(
            f1_all_mean=("f1_all", "mean"),
            f1_all_std=("f1_all", "std"),
            auc_all_mean=("auc_all", "mean"),
            auc_all_std=("auc_all", "std"),
            acc_nan_mean=("acc_nan_only", "mean"),
            auc_nan_mean=("auc_nan_only", "mean"),
            fit_seconds_mean=("fit_seconds", "mean"),
        )
        .reset_index()
    )
    imp_sum.to_csv(RESULTS_DIR / "final_prep_knnimputer_sensitivity.csv", index=False)
    print(f"  -> Exp 2D concluído em {perf_counter()-t0:.1f}s.", flush=True)
    print(knn_sum.sort_values("val_auc_mean", ascending=False).groupby("feature_set").head(3).round(4).to_string(index=False), flush=True)
    return knn_sum, imp_sum


# ---------------------------------------------------------------------------
# FIGURAS DA ETAPA 2 (AUTOSSUFICIENTES)
# ---------------------------------------------------------------------------
def plot_fig04_imputation(imp_sum: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    sub12 = imp_sum[(imp_sum["feature_set"] == "F12") & (imp_sum["model"] == "kNN(k=7)")].copy()
    x = np.arange(len(sub12))
    w = 0.36
    axes[0].barh(x + w / 2, sub12["acc_complete_mean"], height=w, color="#3B6EA5", label="Completos (n=9.200)")
    axes[0].barh(x - w / 2, sub12["acc_nan_only_mean"], height=w, color="#C65A46", label="Com NaN (n=364)")
    axes[0].set_yticks(x, sub12["imputation_pipeline"], fontsize=8)
    axes[0].set_xlim(0.45, 0.90)
    axes[0].set_xlabel("Acurácia média (10 folds)", fontsize=9)
    axes[0].set_title("(a) F12 / kNN(7): Completos vs Com NaN", fontsize=10, fontweight="bold")
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8, loc="lower right")

    sub_geo = sub12.copy()
    colors = [
        "#C65A46" if "mean" in n and "Robust" in n else ("#287A64" if "MissingInd" in n else "#3B6EA5")
        for n in sub_geo["imputation_pipeline"]
    ]
    axes[1].barh(sub_geo["imputation_pipeline"], sub_geo["dist_nan_mean"], color=colors, height=0.62)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Distância euclidiana média dos NaNs à mediana (log)", fontsize=9)
    axes[1].set_title("(b) Isolamento Geométrico dos 364 NaNs (F12)", fontsize=10, fontweight="bold")
    axes[1].invert_yaxis()
    axes[1].tick_params(axis="y", labelleft=False)
    for i, v in enumerate(sub_geo["dist_nan_mean"]):
        axes[1].text(v * 1.08, i, f"{v:.1f}", va="center", fontsize=8)

    sub42 = (
        imp_sum[imp_sum["feature_set"] == "F42"]
        .pivot(index="imputation_pipeline", columns="model", values="auc_all_mean")
        .loc[sub12["imputation_pipeline"]]
    )
    sns.heatmap(sub42, annot=True, fmt=".4f", cmap="YlGnBu", ax=axes[2], cbar_kws={"label": "ROC-AUC"})
    axes[2].set_title("(c) F42 (~23% linhas c/ NaN): AUC por Família", fontsize=10, fontweight="bold")
    axes[2].set_ylabel("")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="y", labelleft=False, labelsize=8)

    fig.suptitle(
        "Investigação do 'Empate' de Imputações: Diluição, Efeito MNAR/MissingIndicator e Escala (10-fold CV)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out = FIGURES_DIR / "fig04_prep_imputation_mechanism.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig05_selection_k(sel_sum: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    labels = {
        "f_classif_raw_robust": "ANOVA F (bruto + Robust — E2)",
        "f_classif_yeojohnson": "ANOVA F (pós-Yeo-Johnson)",
        "mutual_info_yeojohnson": "Mutual Information (pós-YJ)",
        "rf_importance_yeojohnson": "Importância RF (embarcada)",
    }
    palette = {
        "f_classif_raw_robust": "#C65A46",
        "f_classif_yeojohnson": "#E59838",
        "mutual_info_yeojohnson": "#3B6EA5",
        "rf_importance_yeojohnson": "#287A64",
    }
    configs = [
        (axes[0], "F12", "kNN(k=7)", "(a) F12 — kNN(k=7): falha de f_classif bruto"),
        (axes[1], "F42", "kNN(k=15)", "(b) F42 — kNN(k=15): varredura k=4..42"),
        (axes[2], "F42", "RandomForest", "(c) F42 — Random Forest: varredura k=4..42"),
    ]
    for ax, fs, mn, title in configs:
        sub = sel_sum[(sel_sum["feature_set"] == fs) & (sel_sum["model"] == mn)]
        for sel, grp in sub.groupby("selector"):
            grp = grp.sort_values("k")
            ax.plot(grp["k"], grp["auc_mean"], marker="o", linewidth=1.8, color=palette[sel], label=labels[sel])
            ax.fill_between(
                grp["k"],
                grp["auc_mean"] - grp["auc_std"],
                grp["auc_mean"] + grp["auc_std"],
                color=palette[sel],
                alpha=0.10,
            )
        if fs == "F12":
            ax.axvline(8, color="#444", linestyle="--", linewidth=1.0, label="k=8 fixado na E2")
        ax.set_xlabel("Número de atributos selecionados (k)", fontsize=9)
        ax.set_ylabel("ROC-AUC média ± DP (10 folds)", fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7.5, loc="lower right")
    axes[1].legend(fontsize=7.5, loc="lower right")

    fig.suptitle(
        "Justificativa Empírica do Número de Atributos (k) sob Diferentes Critérios de Seleção (10-fold CV)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out = FIGURES_DIR / "fig05_prep_selection_curve.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig06_interactions(sr_sum: pd.DataFrame, fm_sum: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8), gridspec_kw={"width_ratios": [1.0, 1.0, 1.38]})
    scale_order = ["none", "minmax", "standard", "robust", "yeojohnson", "quantile_norm"]
    red_order = ["none", "pca90", "pca95", "lda", "kbest_mi"]

    for ax, fs, title in [
        (axes[0], "F12", "(a) F12: Escala × Redução (kNN, AUC)"),
        (axes[1], "F42", "(b) F42: Escala × Redução (kNN, AUC)"),
    ]:
        piv = sr_sum[sr_sum["feature_set"] == fs].pivot(index="scale", columns="reduction", values="auc_mean")
        piv = piv.reindex(index=scale_order, columns=red_order)
        sns.heatmap(piv, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax, vmin=0.76, vmax=0.955, cbar=(fs == "F42"))
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Redução / Seleção", fontsize=9)
        ax.set_ylabel("Escala / Transformação" if fs == "F12" else "", fontsize=9)
        ax.tick_params(labelsize=8)

    pipe_order = [
        "P0: Mediana (sem escala)",
        "P1: Mediana + Standard",
        "P2: Mediana + Robust",
        "P3: Med+MissInd + YeoJohnson",
        "P4: YJ+MissInd + PCA(95%)",
        "P5: YJ+MissInd + SelectKBest(MI,20)",
        "P6: YJ+MissInd + OneHot(cat)",
        "P7: YJ+MissInd + Oversample50/50",
    ]
    model_order = ["kNN", "LogReg", "MLP", "GaussianNB", "DecisionTree", "RandomForest"]
    piv_fm = fm_sum.pivot(index="pipeline", columns="model", values="auc_mean").reindex(
        index=pipe_order, columns=model_order
    )
    sns.heatmap(piv_fm, annot=True, fmt=".3f", cmap="viridis", ax=axes[2], vmin=0.60, vmax=0.985, cbar_kws={"label": "ROC-AUC"})
    axes[2].set_title("(c) F42: Interação Pipeline × Família de Modelo (AUC)", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Família de Modelo", fontsize=9)
    axes[2].set_ylabel("")
    axes[2].tick_params(labelsize=8)

    fig.suptitle(
        "Grade Ampliada de Pré-processamento: Interações entre Etapas e entre Pipelines × Famílias de Modelos",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out = FIGURES_DIR / "fig06_prep_interactions.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig07_neighbors(knn_sum: pd.DataFrame, imp_sum: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    sub42 = knn_sum[knn_sum["feature_set"] == "F42"]
    for (metric, w), grp in sub42.groupby(["metric", "weights"]):
        grp = grp.sort_values("k")
        ls = "-" if w == "distance" else "--"
        col = "#287A64" if "Manhattan" in metric else "#3B6EA5"
        axes[0].plot(grp["k"], grp["val_auc_mean"], linestyle=ls, marker="o", markersize=4, color=col, label=f"Val: {metric}, {w}")
    tr_u = sub42[(sub42["metric"] == "Manhattan (p=1)") & (sub42["weights"] == "uniform")].sort_values("k")
    axes[0].plot(tr_u["k"], tr_u["train_auc_mean"], linestyle=":", color="#C65A46", linewidth=1.6, label="Treino: Manhattan, uniform")
    axes[0].axvline(7, color="#666", linestyle="-.", linewidth=1.0, label="k=7 (fixo E2)")
    axes[0].set_xlabel("Número de vizinhos (k)", fontsize=9)
    axes[0].set_ylabel("ROC-AUC (10 folds)", fontsize=9)
    axes[0].set_title("(a) F42 — Viés-Variância do KNeighborsClassifier", fontsize=10, fontweight="bold")
    axes[0].legend(fontsize=7.2, loc="lower right")
    axes[0].grid(alpha=0.3)

    for fs, col in [("F12", "#E59838"), ("F42", "#287A64")]:
        grp = knn_sum[(knn_sum["feature_set"] == fs) & (knn_sum["metric"] == "Manhattan (p=1)") & (knn_sum["weights"] == "distance")].sort_values("k")
        axes[1].plot(grp["k"], grp["val_auc_mean"], marker="o", color=col, linewidth=1.8, label=f"{fs} — AUC")
        axes[1].fill_between(grp["k"], grp["val_auc_mean"] - grp["val_auc_std"], grp["val_auc_mean"] + grp["val_auc_std"], color=col, alpha=0.12)
        axes[1].plot(grp["k"], grp["val_f1_mean"], marker="s", linestyle="--", color=col, linewidth=1.4, label=f"{fs} — F1")
    axes[1].axvline(7, color="#666", linestyle="-.", linewidth=1.0)
    axes[1].set_xlabel("Número de vizinhos (k)", fontsize=9)
    axes[1].set_ylabel("Métrica de validação (média ± DP)", fontsize=9)
    axes[1].set_title("(b) F12 vs F42 — Sensibilidade a k (Manhattan, distance)", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(alpha=0.3)

    for fs, col in [("F12", "#E59838"), ("F42", "#287A64")]:
        for w, ls in [("uniform", "--"), ("distance", "-")]:
            grp = imp_sum[(imp_sum["feature_set"] == fs) & (imp_sum["weights"] == w)].sort_values("k_imputer")
            axes[2].plot(grp["k_imputer"], grp["auc_all_mean"], marker="o", linestyle=ls, color=col, label=f"{fs} ({w})")
    axes[2].set_xlabel("n_neighbors do KNNImputer (pós-Yeo-Johnson)", fontsize=9)
    axes[2].set_ylabel("ROC-AUC global (10 folds)", fontsize=9)
    axes[2].set_title("(c) Sensibilidade de n_neighbors no KNNImputer", fontsize=10, fontweight="bold")
    axes[2].legend(fontsize=8, loc="center right")
    axes[2].grid(alpha=0.3)

    fig.suptitle(
        "Definição Empírica do Número de Vizinhos (k): KNeighborsClassifier e KNNImputer (10-fold CV)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out = FIGURES_DIR / "fig07_prep_neighbors_sensitivity.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def run_all() -> dict:
    ensure_dirs()
    raw, y, groups = load_dataset(verify_hash=True)
    splits = make_10fold_splits(raw[F42_FEATURES], y, groups)

    t0 = perf_counter()
    _, imp_sum = run_exp2a_imputation(raw, y, splits)
    sel_sum = run_exp2b_selection_k(raw, y, splits)
    sr_sum, fm_sum = run_exp2c_interactions(raw, y, splits)
    knn_sum, knnim_sum = run_exp2d_neighbors(raw, y, splits)

    f4 = plot_fig04_imputation(imp_sum)
    f5 = plot_fig05_selection_k(sel_sum)
    f6 = plot_fig06_interactions(sr_sum, fm_sum)
    f7 = plot_fig07_neighbors(knn_sum, knnim_sum)

    print(f"\nEtapa 2 concluída em {perf_counter() - t0:.1f}s. Figuras: {f4.name}, {f5.name}, {f6.name}, {f7.name}", flush=True)
    return {
        "imputation": imp_sum,
        "selection_k": sel_sum,
        "scale_reduction": sr_sum,
        "family_interactions": fm_sum,
        "knn_sensitivity": knn_sum,
        "knnimputer_sensitivity": knnim_sum,
    }


if __name__ == "__main__":
    run_all()
