import argparse
import io
import logging
import zipfile
from pathlib import Path

import pandas as pd
import requests

# Configuração de logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# Caminhos
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# URLs base da CVM
DFP_URL = "https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/DFP/DADOS/dfp_cia_aberta_{ano}.zip"

# Contas necessárias por demonstração
CONTAS = {
    "BPA": ["1", "1.01"],        # Ativo Total, Ativo Circulante
    "BPP": ["2", "2.01", "2.01.04", "2.02.01", "2.03"],  # PT, PC, Emp CP, Emp LP, PL
    "DRE": ["3.01", "3.11"],     # Receita Líquida, Lucro Líquido
    "DFC": ["6.01"],             # FCO
}


def baixar_dfp(ano: int) -> Path:
    """Baixa e extrai o zip DFP de um ano. Retorna o diretório extraído."""
    destino = RAW_DIR / f"dfp_{ano}"
    if destino.exists():
        log.info(f"DFP {ano} já existe em {destino}, pulando download.")
        return destino

    url = DFP_URL.format(ano=ano)
    log.info(f"Baixando DFP {ano} de {url}...")
    r = requests.get(url, timeout=120)
    r.raise_for_status()

    destino.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(io.BytesIO(r.content))
    z.extractall(destino)
    log.info(f"DFP {ano} extraído em {destino} ({len(z.namelist())} arquivos)")
    return destino


def carregar_demonstracao(destino: Path, tipo: str, ano: int) -> pd.DataFrame:
    """
    Carrega um CSV de demonstração financeira (BPA, BPP, DRE, DFC_MI).
    Retorna DataFrame vazio se o arquivo não existir.
    """
    # Tenta consolidado primeiro, depois individual
    sufixos = [f"{tipo}_con", f"{tipo}_MI_con"] if tipo == "DFC" else [f"{tipo}_con"]

    for sufixo in sufixos:
        arquivo = destino / f"dfp_cia_aberta_{sufixo}_{ano}.csv"
        if arquivo.exists():
            df = pd.read_csv(arquivo, sep=";", encoding="latin1", low_memory=False)
            log.info(f"  {arquivo.name}: {len(df)} linhas")
            return df

    log.warning(f"  Arquivo {tipo} não encontrado para {ano}")
    return pd.DataFrame()


def normalizar_valor(df: pd.DataFrame) -> pd.DataFrame:
    """Converte VL_CONTA para reais (multiplica por 1000 se ESCALA_MOEDA == MIL)."""
    df = df.copy()
    df["VL_REAL"] = df.apply(
        lambda r: r["VL_CONTA"] * 1000 if r["ESCALA_MOEDA"] == "MIL" else r["VL_CONTA"],
        axis=1
    )
    return df


def filtrar_e_deduplicar(df: pd.DataFrame, contas: list) -> pd.DataFrame:
    """Filtra contas relevantes, mantém só ÚLTIMO período e versão mais recente."""
    if df.empty:
        return df

    df = df[
        (df["ORDEM_EXERC"] == "ÚLTIMO") &
        (df["CD_CONTA"].isin(contas))
    ].copy()

    df = (
        df.sort_values("VERSAO", ascending=False)
        .drop_duplicates(subset=["CD_CVM", "DT_FIM_EXERC", "CD_CONTA"], keep="first")
    )
    return df


def pivotar(df: pd.DataFrame, contas_rename: dict) -> pd.DataFrame:
    """Transforma linhas de contas em colunas e renomeia."""
    if df.empty:
        return df

    pivot = df.pivot_table(
        index=["CD_CVM", "DENOM_CIA", "DT_FIM_EXERC"],
        columns="CD_CONTA",
        values="VL_REAL"
    ).reset_index()
    pivot.columns.name = None
    pivot = pivot.rename(columns=contas_rename)
    return pivot


def calcular_features(ano: int, destino: Path) -> pd.DataFrame:
    """Calcula as 5 features financeiras para um ano. Retorna DataFrame."""
    log.info(f"Calculando features para {ano}...")

    # --- BPA ---
    bpa_raw = carregar_demonstracao(destino, "BPA", ano)
    bpa = filtrar_e_deduplicar(bpa_raw, ["1", "1.01"])
    bpa = normalizar_valor(bpa)
    bpa_pivot = pivotar(bpa, {"1": "Ativo_Total", "1.01": "AC"})

    # --- BPP ---
    bpp_raw = carregar_demonstracao(destino, "BPP", ano)
    bpp = filtrar_e_deduplicar(bpp_raw, ["2", "2.01", "2.01.04", "2.02.01", "2.03"])
    bpp = normalizar_valor(bpp)
    bpp_pivot = pivotar(bpp, {
        "2": "Passivo_Total",
        "2.01": "PC",
        "2.01.04": "Emp_CP",
        "2.02.01": "Emp_LP",
        "2.03": "PL"
    })

    # --- DRE ---
    dre_raw = carregar_demonstracao(destino, "DRE", ano)
    dre = filtrar_e_deduplicar(dre_raw, ["3.01", "3.11"])
    dre = normalizar_valor(dre)
    dre_pivot = pivotar(dre, {"3.01": "Receita_Liquida", "3.11": "Lucro_Liquido"})

    # --- DFC ---
    dfc_raw = carregar_demonstracao(destino, "DFC", ano)
    dfc = filtrar_e_deduplicar(dfc_raw, ["6.01"])
    dfc = normalizar_valor(dfc)
    dfc_pivot = pivotar(dfc, {"6.01": "FCO"})

    # --- Merge ---
    chave = ["CD_CVM", "DENOM_CIA", "DT_FIM_EXERC"]
    df = bpa_pivot.merge(bpp_pivot[["CD_CVM", "DT_FIM_EXERC", "PC", "Emp_CP", "Emp_LP", "PL", "Passivo_Total"]],
                         on=["CD_CVM", "DT_FIM_EXERC"], how="inner")
    df = df.merge(dre_pivot[["CD_CVM", "DT_FIM_EXERC", "Receita_Liquida", "Lucro_Liquido"]],
                  on=["CD_CVM", "DT_FIM_EXERC"], how="inner")
    df = df.merge(dfc_pivot[["CD_CVM", "DT_FIM_EXERC", "FCO"]],
                  on=["CD_CVM", "DT_FIM_EXERC"], how="left")  # left: DFC pode estar ausente

    # --- Features ---
    df["Liquidez_Corrente"] = df.apply(
        lambda r: r["AC"] / r["PC"] if r["PC"] and r["PC"] != 0 else float("nan"), axis=1
    )
    df["Emp_CP"] = df["Emp_CP"].fillna(0)
    df["Emp_LP"] = df["Emp_LP"].fillna(0)
    df["Divida_Bruta"] = df["Emp_CP"] + df["Emp_LP"]
    df["Grau_Alavancagem"] = df.apply(
        lambda r: r["Divida_Bruta"] / r["PL"] if r["PL"] and r["PL"] != 0 else float("nan"), axis=1
    )
    df["Margem_Liquida"] = df.apply(
        lambda r: r["Lucro_Liquido"] / r["Receita_Liquida"] if r["Receita_Liquida"] and r["Receita_Liquida"] != 0 else float("nan"), axis=1
    )
    df["Giro_Ativo"] = df.apply(
        lambda r: r["Receita_Liquida"] / r["Ativo_Total"] if r["Ativo_Total"] and r["Ativo_Total"] != 0 else float("nan"), axis=1
    )

    # --- Validação identidade contábil ---
    df["diff_contabil"] = abs(df["Ativo_Total"] - df["Passivo_Total"]) / df["Ativo_Total"].abs()
    violacoes = (df["diff_contabil"] > 0.01).sum()
    if violacoes > 0:
        log.warning(f"  {violacoes} violações da identidade A=P+PL em {ano}")

    df["ANO"] = ano

    colunas_finais = ["CD_CVM", "DENOM_CIA", "DT_FIM_EXERC", "ANO",
                      "Liquidez_Corrente", "Grau_Alavancagem",
                      "Margem_Liquida", "FCO", "Giro_Ativo"]

    resultado = df[colunas_finais].copy()
    log.info(f"  {ano}: {len(resultado)} empresas processadas")
    return resultado


def rodar_pipeline(ano_inicio: int, ano_fim: int) -> pd.DataFrame:
    """Roda o pipeline para um intervalo de anos e salva o dataset final."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    frames = []
    for ano in range(ano_inicio, ano_fim + 1):
        try:
            destino = baixar_dfp(ano)
            df_ano = calcular_features(ano, destino)
            frames.append(df_ano)
        except Exception as e:
            log.error(f"Erro ao processar {ano}: {e}")
            continue

    if not frames:
        log.error("Nenhum dado processado.")
        return pd.DataFrame()

    df_final = pd.concat(frames, ignore_index=True)

    # Calcula Variação do FCO (precisa de múltiplos anos)
    df_final = df_final.sort_values(["CD_CVM", "DT_FIM_EXERC"])
    df_final["Variacao_FCO"] = df_final.groupby("CD_CVM")["FCO"].diff()

    # Salva
    saida = PROCESSED_DIR / f"features_{ano_inicio}_{ano_fim}.parquet"
    df_final.to_parquet(saida, index=False)
    log.info(f"\nDataset final salvo em {saida}")
    log.info(f"Shape: {df_final.shape}")
    log.info(f"Empresas únicas: {df_final['CD_CVM'].nunique()}")
    log.info(f"Anos cobertos: {sorted(df_final['ANO'].unique())}")

    return df_final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline CVM - Feature Engineering")
    parser.add_argument("--anos", nargs=2, type=int, default=[2010, 2025],
                        metavar=("ANO_INICIO", "ANO_FIM"),
                        help="Intervalo de anos (ex: 2010 2025)")
    args = parser.parse_args()

    rodar_pipeline(args.anos[0], args.anos[1])
