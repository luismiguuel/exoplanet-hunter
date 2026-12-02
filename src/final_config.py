"""Configuração central, taxonomia das 153 colunas e protocolo 10-fold (CIN0144)."""
from __future__ import annotations

import json
import platform
import sys
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "cumulative.csv"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

EXPECTED_DATA_SHA256 = "a85348f20082d24fb14d4a05a9a44c644b801998fad7cec36f8980eb1f0a69ab"
SEED = 42
N_SPLITS = 10
TARGET_MAP = {"FALSE POSITIVE": 0, "CANDIDATE": 1, "CONFIRMED": 1}

# Recorte original das Entregas 1 e 2 (12 atributos físicos)
F12_FEATURES: List[str] = [
    "koi_period",
    "koi_impact",
    "koi_duration",
    "koi_depth",
    "koi_prad",
    "koi_teq",
    "koi_steff",
    "koi_slogg",
    "koi_srad",
    "koi_insol",
    "koi_model_snr",
    "koi_kepmag",
]

# Blocos físicos de F42 (F12 é subconjunto estrito de F42)
F42_BLOCKS: Dict[str, List[str]] = {
    "Trânsito e Órbita": [
        "koi_period",
        "koi_impact",
        "koi_duration",
        "koi_depth",
        "koi_ror",
        "koi_dor",
        "koi_incl",
        "koi_sma",
        "koi_ldm_coeff1",
        "koi_ldm_coeff2",
    ],
    "Objeto e Sinal TCE": [
        "koi_prad",
        "koi_teq",
        "koi_insol",
        "koi_model_snr",
        "koi_num_transits",
        "koi_max_sngle_ev",
        "koi_max_mult_ev",
    ],
    "Estrela e Fotometria": [
        "koi_steff",
        "koi_slogg",
        "koi_srad",
        "koi_kepmag",
        "koi_smet",
        "koi_srho",
        "koi_smass",
        "koi_gmag",
        "koi_rmag",
        "koi_imag",
        "koi_zmag",
        "koi_jmag",
        "koi_hmag",
        "koi_kmag",
    ],
    "Diagnósticos de Centróide": [
        "koi_fwm_stat_sig",
        "koi_fwm_srao",
        "koi_fwm_sdeco",
        "koi_fwm_prao",
        "koi_fwm_pdeco",
        "koi_dicco_mra",
        "koi_dicco_mdec",
        "koi_dicco_msky",
        "koi_dikco_mra",
        "koi_dikco_mdec",
        "koi_dikco_msky",
    ],
}

F42_FEATURES: List[str] = [c for cols in F42_BLOCKS.values() for c in cols]
assert len(F12_FEATURES) == 12
assert len(F42_FEATURES) == 42
assert set(F12_FEATURES).issubset(set(F42_FEATURES))

# Categóricas de procedência/ajuste avaliadas no estudo ampliado de pré-processamento
CATEGORICAL_CONTEXT_FEATURES: List[str] = ["koi_fittype", "koi_sparprov"]

# Taxonomia disjunta completa das 153 colunas
TAXONOMY_GROUPS: Dict[str, List[str]] = {
    "1. Alvo e Target/Catalog Leakage": [
        "koi_disposition",
        "koi_pdisposition",
        "koi_score",
        "kepler_name",
        "koi_fpflag_nt",
        "koi_fpflag_ss",
        "koi_fpflag_co",
        "koi_fpflag_ec",
        "koi_comment",
        "koi_vet_stat",
        "koi_vet_date",
        "koi_disp_prov",
    ],
    "2. Identificadores, Coordenadas e Metadados": [
        "kepid",
        "kepoi_name",
        "ra",
        "dec",
        "ra_str",
        "dec_str",
        "ra_err",
        "dec_err",
        "koi_delivname",
        "koi_quarters",
        "koi_limbdark_mod",
        "koi_trans_mod",
        "koi_sparprov",
        "koi_tce_plnt_num",
        "koi_tce_delivname",
        "koi_datalink_dvs",
        "koi_datalink_dvr",
        "koi_parm_prov",
        "koi_fittype",
    ],
    "3. Estrutural: 100% Vazias (NaN)": [
        "koi_gmag_err",
        "koi_rmag_err",
        "koi_imag_err",
        "koi_zmag_err",
        "koi_kepmag_err",
        "koi_model_dof",
        "koi_model_chisq",
        "koi_eccen_err1",
        "koi_eccen_err2",
        "koi_longp",
        "koi_longp_err1",
        "koi_longp_err2",
        "koi_sma_err1",
        "koi_sma_err2",
        "koi_ingress",
        "koi_ingress_err1",
        "koi_ingress_err2",
        "koi_incl_err1",
        "koi_incl_err2",
        "koi_teq_err1",
        "koi_teq_err2",
        "koi_sage",
        "koi_sage_err1",
        "koi_sage_err2",
    ],
    "4. Estrutural: Constantes Físicas (variância zero)": [
        "koi_ldm_coeff3",
        "koi_ldm_coeff4",
        "koi_eccen",
    ],
    "5. Incertezas / Erros de Medição Populados": [
        "koi_jmag_err",
        "koi_hmag_err",
        "koi_kmag_err",
        "koi_time0bk_err1",
        "koi_time0bk_err2",
        "koi_prad_err1",
        "koi_prad_err2",
        "koi_impact_err1",
        "koi_impact_err2",
        "koi_duration_err1",
        "koi_duration_err2",
        "koi_depth_err1",
        "koi_depth_err2",
        "koi_period_err1",
        "koi_period_err2",
        "koi_ror_err1",
        "koi_ror_err2",
        "koi_dor_err1",
        "koi_dor_err2",
        "koi_steff_err1",
        "koi_steff_err2",
        "koi_slogg_err1",
        "koi_slogg_err2",
        "koi_smet_err1",
        "koi_smet_err2",
        "koi_srad_err1",
        "koi_srad_err2",
        "koi_smass_err1",
        "koi_smass_err2",
        "koi_fwm_sra_err",
        "koi_fwm_sdec_err",
        "koi_fwm_srao_err",
        "koi_fwm_sdeco_err",
        "koi_fwm_prao_err",
        "koi_fwm_pdeco_err",
        "koi_dicco_mra_err",
        "koi_dicco_mdec_err",
        "koi_dicco_msky_err",
        "koi_dikco_mra_err",
        "koi_dikco_mdec_err",
        "koi_dikco_msky_err",
        "koi_time0_err1",
        "koi_time0_err2",
        "koi_insol_err1",
        "koi_insol_err2",
        "koi_srho_err1",
        "koi_srho_err2",
    ],
    "6. Excluídas por Critério Metodológico (época/posição/catálogo/Robovetter)": [
        "koi_time0",
        "koi_time0bk",
        "koi_fwm_sra",
        "koi_fwm_sdec",
        "koi_count",
        "koi_bin_oedp_sig",
    ],
    "7. Atributos Físicos/Observacionais Retidos (F42, contendo F12)": F42_FEATURES,
}

FEATURE_UNITS: Dict[str, str] = {
    "koi_period": "dias",
    "koi_impact": "adimensional",
    "koi_duration": "horas",
    "koi_depth": "ppm",
    "koi_prad": "R_Terra",
    "koi_teq": "K",
    "koi_steff": "K",
    "koi_slogg": "log10(cm/s²)",
    "koi_srad": "R_Sol",
    "koi_insol": "fluxo terrestre",
    "koi_model_snr": "adimensional",
    "koi_kepmag": "mag",
}

F12_LOG_PLOT_COLS = {
    "koi_period",
    "koi_impact",
    "koi_depth",
    "koi_prad",
    "koi_teq",
    "koi_insol",
    "koi_model_snr",
    "koi_srad",
}


def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(verify_hash: bool = True) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Carrega cumulative.csv validando integridade e retorna (df_raw, y, groups)."""
    assert DATA_PATH.exists(), f"Arquivo ausente: {DATA_PATH}"
    file_hash = sha256(DATA_PATH.read_bytes()).hexdigest()
    if verify_hash:
        assert file_hash == EXPECTED_DATA_SHA256, f"Hash divergente: {file_hash}"
    raw = pd.read_csv(DATA_PATH)
    assert raw.shape == (9564, 153), f"Dimensões inesperadas: {raw.shape}"

    # Verifica que a taxonomia cobre exatamente as 153 colunas sem duplicidade
    tax_cols = [c for cols in TAXONOMY_GROUPS.values() for c in cols]
    assert len(tax_cols) == 153, f"Taxonomia tem {len(tax_cols)} colunas"
    assert set(tax_cols) == set(raw.columns), (
        f"Diferença taxonomia vs CSV: "
        f"faltando={set(raw.columns)-set(tax_cols)}, extra={set(tax_cols)-set(raw.columns)}"
    )

    y = raw["koi_disposition"].map(TARGET_MAP)
    assert y.notna().all()
    y = y.astype(int)
    groups = raw["kepid"].copy()
    assert groups.notna().all() and groups.nunique() == 8214
    return raw, y, groups


def make_10fold_splits(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Gera e valida os 10 folds de StratifiedGroupKFold agrupados por kepid."""
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    splits = list(splitter.split(X, y, groups))
    assert len(splits) == N_SPLITS
    for train_idx, test_idx in splits:
        assert set(groups.iloc[train_idx]).isdisjoint(set(groups.iloc[test_idx]))
        assert y.iloc[train_idx].nunique() == 2 and y.iloc[test_idx].nunique() == 2
    return splits


def collect_environment_metadata() -> Dict[str, object]:
    pkgs = [
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "matplotlib",
        "seaborn",
        "joblib",
        "threadpoolctl",
        "ipykernel",
        "nbformat",
        "nbclient",
    ]
    versions = {"python": sys.version.split()[0]}
    for pkg in pkgs:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = "not installed"
    return {
        "data_path": "data/cumulative.csv",
        "data_sha256": EXPECTED_DATA_SHA256,
        "seed": SEED,
        "cv_outer": f"StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED})",
        "group_column": "kepid",
        "n_samples": 9564,
        "n_groups": 8214,
        "f12_count": len(F12_FEATURES),
        "f42_count": len(F42_FEATURES),
        "f12_features": F12_FEATURES,
        "f42_features": F42_FEATURES,
        "f42_blocks": F42_BLOCKS,
        "target_mapping": TARGET_MAP,
        "platform": platform.platform(),
        "versions": versions,
    }


def save_metadata(extra: Dict[str, object] | None = None) -> Path:
    ensure_dirs()
    meta = collect_environment_metadata()
    if extra:
        meta.update(extra)
    out = RESULTS_DIR / "final_metadata.json"
    out.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
