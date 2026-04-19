import pandas as pd
import pytest

from src.domain.pipeline_itr import filtrar_e_deduplicar, dt_para_trimestre


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_itr_df(rows: list[dict]) -> pd.DataFrame:
    """Cria DataFrame ITR sintético a partir de lista de dicts."""
    return pd.DataFrame(rows)


def _base_row(cd_cvm: int, dt_fim: str, cd_conta: str, versao: int, vl_conta: float = 1000.0) -> dict:
    """Linha base de um registro ITR."""
    return {
        "CD_CVM": cd_cvm,
        "DT_FIM_EXERC": dt_fim,
        "CD_CONTA": cd_conta,
        "VERSAO": versao,
        "VL_CONTA": vl_conta,
        "DENOM_CIA": f"Empresa {cd_cvm}",
    }


# ---------------------------------------------------------------------------
# Testes — filtrar_e_deduplicar
# ---------------------------------------------------------------------------


def test_filtrar_e_deduplicar_removes_duplicates():
    # Verifica que filtrar_e_deduplicar remove duplicatas por (CD_CVM, DT_FIM_EXERC, CD_CONTA)
    rows = [
        _base_row(1001, "2023-03-31", "1", versao=1, vl_conta=1000.0),
        _base_row(1001, "2023-03-31", "1", versao=2, vl_conta=1100.0),  # duplicata, versão mais nova
        _base_row(1001, "2023-03-31", "1", versao=3, vl_conta=1200.0),  # duplicata, versão mais nova ainda
    ]
    df = _make_itr_df(rows)
    result = filtrar_e_deduplicar(df, contas=["1"])

    assert len(result) == 1, f"Esperado 1 linha após deduplicação, obtido {len(result)}"


def test_filtrar_e_deduplicar_keeps_latest_version():
    # Verifica que mantém a versão mais recente (VERSAO maior)
    rows = [
        _base_row(1001, "2023-03-31", "1", versao=1, vl_conta=1000.0),
        _base_row(1001, "2023-03-31", "1", versao=5, vl_conta=9999.0),  # versão mais recente
        _base_row(1001, "2023-03-31", "1", versao=3, vl_conta=3000.0),
    ]
    df = _make_itr_df(rows)
    result = filtrar_e_deduplicar(df, contas=["1"])

    assert len(result) == 1
    assert result.iloc[0]["VL_CONTA"] == 9999.0, (
        f"Esperado VL_CONTA=9999.0 (versão 5), obtido {result.iloc[0]['VL_CONTA']}"
    )
    assert result.iloc[0]["VERSAO"] == 5


def test_filtrar_e_deduplicar_idempotent():
    # Property 2: Idempotência da deduplicação ITR
    # Aplicar filtrar_e_deduplicar duas vezes deve dar o mesmo resultado que uma vez
    rows = [
        _base_row(1001, "2023-03-31", "1", versao=1, vl_conta=1000.0),
        _base_row(1001, "2023-03-31", "1", versao=2, vl_conta=2000.0),
        _base_row(1001, "2023-06-30", "1", versao=1, vl_conta=1500.0),
        _base_row(1002, "2023-03-31", "1", versao=1, vl_conta=500.0),
        _base_row(1002, "2023-03-31", "1", versao=3, vl_conta=700.0),
    ]
    df = _make_itr_df(rows)
    contas = ["1"]

    result_once = filtrar_e_deduplicar(df, contas=contas).reset_index(drop=True)
    result_twice = filtrar_e_deduplicar(result_once.copy(), contas=contas).reset_index(drop=True)

    assert len(result_once) == len(result_twice), (
        f"Idempotência violada: 1ª aplicação={len(result_once)} linhas, "
        f"2ª aplicação={len(result_twice)} linhas"
    )
    pd.testing.assert_frame_equal(
        result_once.sort_values(["CD_CVM", "DT_FIM_EXERC"]).reset_index(drop=True),
        result_twice.sort_values(["CD_CVM", "DT_FIM_EXERC"]).reset_index(drop=True),
    )


# ---------------------------------------------------------------------------
# Testes — dt_para_trimestre
# ---------------------------------------------------------------------------


def test_dt_para_trimestre_standard():
    # Verifica mapeamento padrão: março→Q1, junho→Q2, setembro→Q3, dezembro→Q4
    datas = pd.Series(["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31"])
    result = dt_para_trimestre(datas)

    assert result.iloc[0] == "2023-Q1", f"Março deve mapear para Q1, obtido: {result.iloc[0]}"
    assert result.iloc[1] == "2023-Q2", f"Junho deve mapear para Q2, obtido: {result.iloc[1]}"
    assert result.iloc[2] == "2023-Q3", f"Setembro deve mapear para Q3, obtido: {result.iloc[2]}"
    assert result.iloc[3] == "2023-Q4", f"Dezembro deve mapear para Q4, obtido: {result.iloc[3]}"


def test_dt_para_trimestre_nonstandard():
    # Verifica mapeamento de meses não-padrão (exercício fiscal não-calendário)
    # jan/fev → Q1, abr/mai → Q2, jul/ago → Q3, out/nov → Q4
    datas = pd.Series([
        "2023-01-31",  # janeiro → Q1
        "2023-02-28",  # fevereiro → Q1
        "2023-04-30",  # abril → Q2
        "2023-05-31",  # maio → Q2
        "2023-07-31",  # julho → Q3
        "2023-08-31",  # agosto → Q3
        "2023-10-31",  # outubro → Q4
        "2023-11-30",  # novembro → Q4
    ])
    result = dt_para_trimestre(datas)

    assert result.iloc[0] == "2023-Q1", f"Janeiro deve mapear para Q1, obtido: {result.iloc[0]}"
    assert result.iloc[1] == "2023-Q1", f"Fevereiro deve mapear para Q1, obtido: {result.iloc[1]}"
    assert result.iloc[2] == "2023-Q2", f"Abril deve mapear para Q2, obtido: {result.iloc[2]}"
    assert result.iloc[3] == "2023-Q2", f"Maio deve mapear para Q2, obtido: {result.iloc[3]}"
    assert result.iloc[4] == "2023-Q3", f"Julho deve mapear para Q3, obtido: {result.iloc[4]}"
    assert result.iloc[5] == "2023-Q3", f"Agosto deve mapear para Q3, obtido: {result.iloc[5]}"
    assert result.iloc[6] == "2023-Q4", f"Outubro deve mapear para Q4, obtido: {result.iloc[6]}"
    assert result.iloc[7] == "2023-Q4", f"Novembro deve mapear para Q4, obtido: {result.iloc[7]}"
