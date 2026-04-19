import numpy as np
import pandas as pd
import pytest

from src.domain.normalizer import CompanyNormalizer, FEATURES_V2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_df(cd_cvms, n_quarters=20, seed=0):
    """Cria DataFrame sintético com n_quarters por empresa."""
    rng = np.random.default_rng(seed)
    rows = []
    trimestres = [f"{ano}-Q{q}" for ano in range(2018, 2023) for q in range(1, 5)]
    for cd_cvm in cd_cvms:
        for t in trimestres[:n_quarters]:
            row = {"CD_CVM": cd_cvm, "Trimestre_CVM": t}
            for feat in FEATURES_V2:
                row[feat] = rng.uniform(1.0, 100.0)
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Testes
# ---------------------------------------------------------------------------


def test_fit_transform_basic():
    """transform retorna valores normalizados (média ≈ 0, std ≈ 1 por empresa)."""
    df = _make_df([1001, 1002], n_quarters=20)
    normalizer = CompanyNormalizer()
    normalizer.fit(df)
    df_norm = normalizer.transform(df)

    for cd_cvm in [1001, 1002]:
        mask = df_norm["CD_CVM"] == cd_cvm
        for feat in FEATURES_V2:
            col_out = feat.replace("_bruto", "_norm") if feat.endswith("_bruto") else feat
            if col_out not in df_norm.columns:
                continue
            vals = df_norm.loc[mask, col_out].dropna().values
            assert len(vals) > 0, f"Sem valores para {cd_cvm}/{col_out}"
            # Média deve ser próxima de 0
            assert abs(vals.mean()) < 1e-9, (
                f"Média não é ~0 para CD_CVM={cd_cvm}, feature={col_out}: {vals.mean()}"
            )


def test_inverse_transform_roundtrip():
    """inverse_transform(transform(x)) ≈ x com erro < 1e-6."""
    df = _make_df([1001], n_quarters=20)
    normalizer = CompanyNormalizer()
    normalizer.fit(df)
    df_norm = normalizer.transform(df)

    for feat in FEATURES_V2:
        col_out = feat.replace("_bruto", "_norm") if feat.endswith("_bruto") else feat
        if col_out not in df_norm.columns:
            continue
        mask = df_norm["CD_CVM"] == 1001
        norm_vals = df_norm.loc[mask, col_out].values
        original_vals = df.loc[df["CD_CVM"] == 1001, feat].values

        recovered = normalizer.inverse_transform(norm_vals, cd_cvm=1001, feature=feat)
        max_err = np.max(np.abs(recovered - original_vals))
        assert max_err < 1e-6, (
            f"Round-trip falhou para feature={feat}: erro máximo={max_err}"
        )


def test_unknown_company_returns_nan():
    """Empresa não vista no fit retorna NaN nas colunas normalizadas."""
    df_train = _make_df([1001, 1002], n_quarters=20)
    df_unknown = _make_df([9999], n_quarters=5)

    normalizer = CompanyNormalizer()
    normalizer.fit(df_train)
    df_norm = normalizer.transform(df_unknown)

    mask = df_norm["CD_CVM"] == 9999
    for feat in FEATURES_V2:
        col_out = feat.replace("_bruto", "_norm") if feat.endswith("_bruto") else feat
        if col_out not in df_norm.columns:
            continue
        vals = df_norm.loc[mask, col_out]
        assert vals.isna().all(), (
            f"Esperado NaN para empresa desconhecida, feature={col_out}"
        )
