"""Etapa 1 — Auditoria autossuficiente da base (153 atributos, F12 vs F42) e figuras EDA."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import f_oneway, spearmanr
from sklearn.metrics import roc_auc_score

from src.final_config import (
    F12_FEATURES,
    F12_LOG_PLOT_COLS,
    F42_BLOCKS,
    F42_FEATURES,
    FEATURE_UNITS,
    FIGURES_DIR,
    RESULTS_DIR,
    TAXONOMY_GROUPS,
    ensure_dirs,
    load_dataset,
    make_10fold_splits,
    save_metadata,
)

sns.set_theme(style="whitegrid", context="paper")


def build_taxonomy_tables(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    feature_to_block = {c: blk for blk, cols in F42_BLOCKS.items() for c in cols}
    n = len(raw)
    for group_name, cols in TAXONOMY_GROUPS.items():
        for c in cols:
            s = raw[c]
            n_miss = int(s.isna().sum())
            n_uniq = int(s.nunique(dropna=True))
            rows.append(
                {
                    "column": c,
                    "taxonomy_group": group_name,
                    "physical_block": feature_to_block.get(c, ""),
                    "in_F12": c in F12_FEATURES,
                    "in_F42": c in F42_FEATURES,
                    "dtype": str(s.dtype),
                    "missing_count": n_miss,
                    "missing_pct": round(n_miss / n * 100.0, 2),
                    "n_unique_nonnull": n_uniq,
                    "is_empty_100pct": n_miss == n,
                    "is_constant_nonnull": n_uniq == 1,
                }
            )
    tax_df = pd.DataFrame(rows)
    assert len(tax_df) == 153

    summary_df = (
        tax_df.groupby("taxonomy_group", sort=True)
        .agg(
            n_columns=("column", "count"),
            n_empty_100pct=("is_empty_100pct", "sum"),
            n_constant=("is_constant_nonnull", "sum"),
            mean_missing_pct=("missing_pct", "mean"),
        )
        .reset_index()
    )
    return tax_df, summary_df


def build_descriptive_table(raw: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    feature_to_block = {c: blk for blk, cols in F42_BLOCKS.items() for c in cols}
    n = len(raw)
    rows = []
    for c in F42_FEATURES:
        s = pd.to_numeric(raw[c], errors="coerce")
        valid_mask = s.notna()
        sv = s[valid_mask]
        yv = y[valid_mask]
        q1, med, q3 = np.percentile(sv, [25, 50, 75])
        iqr = q3 - q1
        mean = float(sv.mean())
        std = float(sv.std(ddof=1))
        skew = float(sv.skew())
        rho, _ = spearmanr(sv, yv)
        g0 = sv[yv == 0]
        g1 = sv[yv == 1]
        f_val, _ = f_oneway(g0, g1)
        raw_auc = roc_auc_score(yv, sv)
        auc_dir = max(raw_auc, 1.0 - raw_auc)
        rows.append(
            {
                "feature": c,
                "block": feature_to_block[c],
                "in_F12": c in F12_FEATURES,
                "count": int(valid_mask.sum()),
                "missing": int((~valid_mask).sum()),
                "missing_pct": round(float((~valid_mask).mean() * 100.0), 2),
                "mean": mean,
                "std": std,
                "min": float(sv.min()),
                "q1": float(q1),
                "median": float(med),
                "q3": float(q3),
                "max": float(sv.max()),
                "iqr": float(iqr),
                "skew": skew,
                "mean_minus_med_over_iqr": (mean - med) / iqr if iqr > 0 else np.nan,
                "spearman_target": float(rho),
                "anova_f": float(f_val),
                "univariate_roc_auc": float(auc_dir),
                "auc_direction": "+" if raw_auc >= 0.5 else "-",
                "median_class0_fp": float(g0.median()),
                "median_class1_pos": float(g1.median()),
            }
        )
    df_desc = pd.DataFrame(rows).sort_values("univariate_roc_auc", ascending=False).reset_index(drop=True)
    return df_desc


def build_10fold_scheme(raw: pd.DataFrame, y: pd.Series, groups: pd.Series) -> pd.DataFrame:
    splits = make_10fold_splits(raw[F42_FEATURES], y, groups)
    rows = []
    for fold, (tr, te) in enumerate(splits, 1):
        shared = set(groups.iloc[tr]) & set(groups.iloc[te])
        rows.append(
            {
                "fold": fold,
                "n_train": len(tr),
                "n_test": len(te),
                "stars_train": int(groups.iloc[tr].nunique()),
                "stars_test": int(groups.iloc[te].nunique()),
                "shared_stars": len(shared),
                "pos_rate_train": float(y.iloc[tr].mean()),
                "pos_rate_test": float(y.iloc[te].mean()),
                "n_fp_test": int((y.iloc[te] == 0).sum()),
                "n_pos_test": int((y.iloc[te] == 1).sum()),
            }
        )
    return pd.DataFrame(rows)


def plot_fig01_distributions_f12(raw: pd.DataFrame) -> Path:
    """Painel autossuficiente 4x3 contendo TODOS os 12 histogramas e boxplots."""
    fig = plt.figure(figsize=(14, 13.5))
    outer = gridspec.GridSpec(4, 3, wspace=0.28, hspace=0.45)

    for idx, col in enumerate(F12_FEATURES):
        inner = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer[idx], height_ratios=[3.2, 1.0], hspace=0.06
        )
        ax_hist = fig.add_subplot(inner[0])
        ax_box = fig.add_subplot(inner[1], sharex=ax_hist)

        vals = raw[col].dropna().to_numpy()
        unit = FEATURE_UNITS[col]
        if col in F12_LOG_PLOT_COLS:
            plot_vals = np.log10(1.0 + np.clip(vals, a_min=0.0, a_max=None))
            xlabel = f"log10(1 + {col}) [{unit}]"
        else:
            plot_vals = vals
            xlabel = f"{col} [{unit}]"

        sns.histplot(plot_vals, bins=32, color="#3B6EA5", edgecolor="white", linewidth=0.3, ax=ax_hist)
        med = np.median(plot_vals)
        ax_hist.axvline(med, color="#C65A46", linestyle="--", linewidth=1.1, label="Mediana")
        ax_hist.set_title(f"{col} (n={len(vals)}, NaN={raw[col].isna().sum()})", fontsize=9.5, fontweight="bold")
        ax_hist.set_ylabel("Freq.", fontsize=8)
        ax_hist.tick_params(labelbottom=False, labelsize=7.5)

        sns.boxplot(
            x=plot_vals,
            color="#8FC9AE",
            fliersize=1.8,
            linewidth=0.9,
            flierprops={"markerfacecolor": "#555555", "alpha": 0.35},
            ax=ax_box,
        )
        ax_box.set_xlabel(xlabel, fontsize=8)
        ax_box.set_yticks([])
        ax_box.tick_params(labelsize=7.5)

    fig.suptitle(
        "Distribuições Completas (Histogramas + Boxplots) dos 12 Atributos Físicos de F12",
        fontsize=13,
        fontweight="bold",
        y=0.992,
    )
    out = FIGURES_DIR / "fig01_eda_distributions_f12.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig02_correlations_and_scatters(raw: pd.DataFrame, y: pd.Series, desc_f42: pd.DataFrame) -> Path:
    """Painel combinado: Top-20 AUC univariada (F42 vs F12), Heatmap Spearman (F12) e 3 dispersões completas."""
    fig = plt.figure(figsize=(16.5, 11.4))
    gs = gridspec.GridSpec(2, 6, height_ratios=[1.15, 1.0], hspace=0.40, wspace=0.72)

    # Topo Esquerda (colunas 0..2): Top 20 atributos de F42 por AUC univariada
    ax_top = fig.add_subplot(gs[0, :3])
    top20 = desc_f42.head(20).iloc[::-1]
    colors = ["#287A64" if in12 else "#3B6EA5" for in12 in top20["in_F12"]]
    ax_top.barh(top20["feature"], top20["univariate_roc_auc"], color=colors, edgecolor="none", height=0.72)
    ax_top.axvline(0.5, color="#888888", linestyle=":", linewidth=1.0)
    ax_top.set_xlim(0.48, 0.80)
    ax_top.set_xlabel("ROC-AUC Univariada (poder discriminativo isolado)", fontsize=9)
    ax_top.set_title("(a) Top 20 Atributos Físicos em F42 vs Recorte F12", fontsize=10.5, fontweight="bold")
    for i, (_, r) in enumerate(top20.iterrows()):
        ax_top.text(r["univariate_roc_auc"] + 0.004, i, f"{r['univariate_roc_auc']:.3f}", va="center", fontsize=7.5)
    from matplotlib.patches import Patch
    ax_top.legend(
        handles=[
            Patch(color="#287A64", label="Presente em F12 (E1/E2)"),
            Patch(color="#3B6EA5", label="Novo em F42 (omitido na E1/E2)"),
        ],
        loc="lower right",
        fontsize=8,
    )
    ax_top.tick_params(labelsize=8)

    # Topo Direita (colunas 3..5): Heatmap de Spearman em F12 + alvo
    ax_hm = fig.add_subplot(gs[0, 3:])
    df_hm = raw[F12_FEATURES].copy()
    df_hm["target"] = y.values
    corr = df_hm.corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        annot_kws={"size": 7},
        cbar_kws={"shrink": 0.8},
        ax=ax_hm,
    )
    ax_hm.set_title("(b) Correlação de Spearman em F12 e Alvo Binário", fontsize=10.5, fontweight="bold")
    ax_hm.tick_params(labelsize=8)

    # Base: AS 3 DISPERSÕES COMPLETAS (incluindo a 3ª: koi_srad x koi_slogg!)
    scatter_pairs = [
        ("koi_depth", "koi_model_snr", True, True, "(c) Profundidade × Sinal-Ruído"),
        ("koi_teq", "koi_insol", True, True, "(d) Temp. Equilíbrio × Insolação"),
        ("koi_srad", "koi_slogg", True, False, "(e) Raio Estelar × Gravidade Superficial"),
    ]
    df_sc = raw[F12_FEATURES].copy()
    df_sc["target"] = y.values
    for idx, (xc, yc, lx, ly, title) in enumerate(scatter_pairs):
        ax = fig.add_subplot(gs[1, idx * 2 : (idx + 1) * 2])
        sub = df_sc[[xc, yc, "target"]].dropna()
        if lx:
            sub = sub[sub[xc] > 0]
        if ly:
            sub = sub[sub[yc] > 0]
        for cls, color, lbl in [(0, "#C65A46", "Falso Positivo (0)"), (1, "#287A64", "Cand./Conf. (1)")]:
            p = sub[sub["target"] == cls]
            ax.scatter(p[xc], p[yc], s=8, alpha=0.25, color=color, label=lbl, rasterized=True)
        if lx:
            ax.set_xscale("log")
        if ly:
            ax.set_yscale("log")
        ax.set_xlabel(f"{xc} ({FEATURE_UNITS[xc]})", fontsize=8.5)
        ax.set_ylabel(f"{yc} ({FEATURE_UNITS[yc]})", fontsize=8.5)
        ax.set_title(f"{title}\n(n={len(sub)}; omitidos={len(df_sc)-len(sub)})", fontsize=9.5, fontweight="bold")
        ax.tick_params(labelsize=8)
        if idx == 0:
            ax.legend(fontsize=8, markerscale=1.8, loc="upper left")

    fig.suptitle(
        "Poder Discriminativo (F42 vs F12), Correlações de Spearman e Três Dispersões Físicas",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    out = FIGURES_DIR / "fig02_eda_correlations_and_scatters.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig03_missingness_mnar(raw: pd.DataFrame, desc_f12: pd.DataFrame) -> Path:
    """Evidência visual do padrão MNAR (koi_fittype='none') e deslocamento (média-mediana)/IQR."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Painel A: Distribuição de classes por padrão de ausência em F12
    cols8 = ["koi_impact", "koi_depth", "koi_prad", "koi_teq", "koi_steff", "koi_slogg", "koi_srad", "koi_model_snr"]
    miss8 = raw[cols8].isna().all(axis=1)
    miss_insol = raw["koi_insol"].isna()
    group_lbl = np.where(
        miss8 & miss_insol,
        "9 NaNs em F12\n(fittype='none', n=321)",
        np.where(
            miss8 & ~miss_insol,
            "8 NaNs, insol presente\n(fittype='none', n=42)",
            "Sem bloco de 8 NaNs\n(n=9.201)",
        ),
    )
    ct = pd.crosstab(group_lbl, raw["koi_disposition"], normalize="index") * 100.0
    order = [
        "Sem bloco de 8 NaNs\n(n=9.201)",
        "9 NaNs em F12\n(fittype='none', n=321)",
        "8 NaNs, insol presente\n(fittype='none', n=42)",
    ]
    ct = ct.reindex(order)[["FALSE POSITIVE", "CANDIDATE", "CONFIRMED"]]
    ct.plot(
        kind="bar",
        stacked=True,
        color=["#C65A46", "#E5B25D", "#287A64"],
        ax=axes[0],
        width=0.56,
        rot=0,
    )
    axes[0].set_ylabel("Proporção de objetos (%)", fontsize=9.5)
    axes[0].set_xlabel("")
    axes[0].set_title("(a) Padrão MNAR: Ausências em Bloco × Classe", fontsize=10.5, fontweight="bold", pad=26)
    axes[0].set_ylim(0, 105)
    for idx, row in enumerate(ct.itertuples(index=False)):
        fp, cand, conf = row
        axes[0].text(idx, fp / 2, f"{fp:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        if cand >= 6:
            axes[0].text(idx, fp + cand / 2, f"{cand:.1f}%", ha="center", va="center", color="#222", fontweight="bold", fontsize=8)
        if conf >= 6:
            axes[0].text(idx, fp + cand + conf / 2, f"{conf:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8)
    axes[0].legend(
        title="",
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.10),
        ncol=3,
        frameon=True,
    )
    axes[0].tick_params(labelsize=8.5)

    # Painel B: Deslocamento (Média - Mediana) / IQR nos 12 atributos de F12
    sub = desc_f12.sort_values("mean_minus_med_over_iqr", ascending=True)
    bar_colors = ["#C65A46" if abs(v) > 2 else "#3B6EA5" for v in sub["mean_minus_med_over_iqr"]]
    axes[1].barh(sub["feature"], sub["mean_minus_med_over_iqr"], color=bar_colors, height=0.68)
    axes[1].axvline(0, color="#444444", linewidth=0.9)
    axes[1].set_xlabel("(Média − Mediana) / IQR  [unidades pós-RobustScaler]", fontsize=9.5)
    axes[1].set_title("(b) Deslocamento Geométrico da Imputação por Média vs Mediana", fontsize=10.5, fontweight="bold", pad=14)
    for i, (_, r) in enumerate(sub.iterrows()):
        val = r["mean_minus_med_over_iqr"]
        offset = 0.25 if val >= 0 else -0.25
        ha = "left" if val >= 0 else "right"
        axes[1].text(val + offset, i, f"{val:+.2f}", va="center", ha=ha, fontsize=8)
    axes[1].set_xlim(-2.2, 21.0)
    axes[1].tick_params(labelsize=8.5)

    fig.suptitle(
        "Diagnóstico de Ausências em Bloco (MNAR) e Efeito Geométrico sob RobustScaler",
        fontsize=12.5,
        fontweight="bold",
        y=1.08,
    )
    plt.tight_layout()
    out = FIGURES_DIR / "fig03_eda_missingness_mnar.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def run_all() -> dict:
    ensure_dirs()
    raw, y, groups = load_dataset(verify_hash=True)

    tax_df, tax_summary = build_taxonomy_tables(raw)
    tax_df.to_csv(RESULTS_DIR / "final_eda_taxonomy_153.csv", index=False)
    tax_summary.to_csv(RESULTS_DIR / "final_eda_taxonomy_summary.csv", index=False)

    desc_f42 = build_descriptive_table(raw, y)
    desc_f42.to_csv(RESULTS_DIR / "final_eda_descriptive_f42.csv", index=False)
    desc_f12 = desc_f42[desc_f42["in_F12"]].copy()
    desc_f12 = desc_f12.set_index("feature").loc[F12_FEATURES].reset_index()
    desc_f12.to_csv(RESULTS_DIR / "final_eda_descriptive_f12.csv", index=False)

    fold_scheme = build_10fold_scheme(raw, y, groups)
    fold_scheme.to_csv(RESULTS_DIR / "final_fold_scheme_10fold.csv", index=False)

    f1 = plot_fig01_distributions_f12(raw)
    f2 = plot_fig02_correlations_and_scatters(raw, y, desc_f42)
    f3 = plot_fig03_missingness_mnar(raw, desc_f12)

    save_metadata()
    print("Taxonomia 153 colunas salva:", RESULTS_DIR / "final_eda_taxonomy_153.csv")
    print(tax_summary.to_string(index=False))
    print("\nEsquema 10-fold (StratifiedGroupKFold por kepid):")
    print(fold_scheme.to_string(index=False))
    print("\nTop 10 F42 por ROC-AUC univariada:")
    print(
        desc_f42[["feature", "block", "in_F12", "missing_pct", "median", "iqr", "skew", "anova_f", "univariate_roc_auc"]]
        .head(10)
        .to_string(index=False)
    )
    print("\nFiguras geradas:", f1.name, f2.name, f3.name)
    return {
        "taxonomy": tax_df,
        "taxonomy_summary": tax_summary,
        "desc_f42": desc_f42,
        "desc_f12": desc_f12,
        "fold_scheme": fold_scheme,
    }


if __name__ == "__main__":
    run_all()
