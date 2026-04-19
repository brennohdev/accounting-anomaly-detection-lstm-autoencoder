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

# URL base da CVM para ITR
ITR_URL = "https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/ITR/DADOS/itr_cia_aberta_{ano}.zip"

# Contas necessárias por demonstração (mesmas do pipeline DFP)
CONTAS = {
    "BPA": ["1", "1.01"],                              # Ativo Total, Ativo Circulante
    "BPP": ["2", "2.01", "2.01.04", "2.02.01", "2.03"],  # PT, PC, Emp CP, Emp LP, PL
    "DRE": ["3.01", "3.11"],                           # Receita Líquida, Lucro Líquido
    "DFC": ["6.01"],                                   # FCO
}

# Mapeamento de mês → trimestre
MES_TRIMESTRE = {3: "Q1", 6: "Q2", 9: "Q3", 12: "Q4"}


def baixar_itr(ano: int) -> Path:
    """Baixa e extrai o zip ITR de um ano. Retorna o diretório extraído. Idempotente."""
    destino = RAW_DIR / f"itr_{ano}"
    if destino.exists():
        log.info(f"ITR {ano} já existe em {destino}, pulando download.")
        return destino

    url = ITR_URL.format(ano=ano)
    log.info(f"Baixando ITR {ano} de {url}...")
    r = requests.get(url, timeout=120)
    r.raise_for_status()

    destino.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(io.BytesIO(r.content))
    z.extractall(destino)
    log.info(f"ITR {ano} extraído em {destino} ({len(z.namelist())} arquivos)")
    return destino


def carregar_demonstracao_itr(destino: Path, tipo: str, ano: int) -> pd.DataFrame:
    """
    Carrega um CSV de demonstração financeira ITR (BPA, BPP, DRE, DFC).
    Tenta consolidado (_con) primeiro, depois individual (_ind).
    Retorna DataFrame vazio se nenhum existir.
    """
    # DFC tem sufixo especial MI (método indireto)
    if tipo == "DFC":
        candidatos = [
            destino / f"itr_cia_aberta_DFC_MI_con_{ano}.csv",
            destino / f"itr_cia_aberta_DFC_MD_con_{ano}.csv",
            destino / f"itr_cia_aberta_DFC_MI_ind_{ano}.csv",
            destino / f"itr_cia_aberta_DFC_MD_ind_{ano}.csv",
        ]
    else:
        candidatos = [
            destino / f"itr_cia_aberta_{tipo}_con_{ano}.csv",
            destino / f"itr_cia_aberta_{tipo}_ind_{ano}.csv",
        ]

    for arquivo in candidatos:
        if arquivo.exists():
            df = pd.read_csv(arquivo, sep=";", encoding="latin1", low_memory=False)
            log.info(f"  {arquivo.name}: {len(df)} linhas")
            return df

    log.warning(f"  Arquivo {tipo} não encontrado para ITR {ano} em {destino}")
    return pd.DataFrame()


def normalizar_valor(df: pd.DataFrame) -> pd.DataFrame:
    """Converte VL_CONTA para reais (multiplica por 1000 se ESCALA_MOEDA == 'MIL')."""
    df = df.copy()
    df["VL_REAL"] = df.apply(
        lambda r: r["VL_CONTA"] * 1000 if r.get("ESCALA_MOEDA") == "MIL" else r["VL_CONTA"],
        axis=1
    )
    return df


def filtrar_e_deduplicar(df: pd.DataFrame, contas: list) -> pd.DataFrame:
    """
    Filtra contas relevantes e mantém apenas a versão mais recente por
    (CD_CVM, CD_CONTA, DT_FIM_EXERC). Idempotente.
    
    Nos dados ITR não há coluna ORDEM_EXERC — todos os registros são do período atual.
    """
    if df.empty:
        return df

    df = df[df["CD_CONTA"].isin(contas)].copy()

    # Deduplicação por versão mais recente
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
        values="VL_REAL",
        aggfunc="first"
    ).reset_index()
    pivot.columns.name = None
    pivot = pivot.rename(columns=contas_rename)
    return pivot


def dt_para_trimestre(dt_series: pd.Series) -> pd.Series:
    """
    Converte série de datas para formato Trimestre_CVM (YYYY-QN).
    Empresas com exercício fiscal não-padrão são mapeadas para o trimestre
    mais próximo (ex: fevereiro → Q1, maio → Q2, agosto → Q3, novembro → Q4).
    """
    datas = pd.to_datetime(dt_series)
    def _mapear(d):
        # Mapeamento padrão CVM
        if d.month in MES_TRIMESTRE:
            return f"{d.year}-{MES_TRIMESTRE[d.month]}"
        # Exercício fiscal não-padrão: mapear para trimestre mais próximo
        if d.month in (1, 2):    # jan/fev → Q1 do mesmo ano
            return f"{d.year}-Q1"
        elif d.month in (4, 5):  # abr/mai → Q2
            return f"{d.year}-Q2"
        elif d.month in (7, 8):  # jul/ago → Q3
            return f"{d.year}-Q3"
        else:                    # out/nov → Q4
            return f"{d.year}-Q4"
    return datas.apply(_mapear)


def calcular_features_itr(ano: int, destino: Path) -> pd.DataFrame:
    """
    Calcula as 8 features financeiras para um ano ITR.
    Retorna DataFrame com 5 features + AT_bruto, PT_bruto, PL_bruto.
    """
    log.info(f"Calculando features ITR para {ano}...")

    # --- BPA ---
    bpa_raw = carregar_demonstracao_itr(destino, "BPA", ano)
    bpa = filtrar_e_deduplicar(bpa_raw, ["1", "1.01"])
    if not bpa.empty:
        bpa = normalizar_valor(bpa)
    bpa_pivot = pivotar(bpa, {"1": "AT_bruto", "1.01": "AC"})

    # --- BPP ---
    bpp_raw = carregar_demonstracao_itr(destino, "BPP", ano)
    bpp = filtrar_e_deduplicar(bpp_raw, ["2", "2.01", "2.01.04", "2.02.01", "2.03"])
    if not bpp.empty:
        bpp = normalizar_valor(bpp)
    bpp_pivot = pivotar(bpp, {
        "2": "PassivoMaisP_bruto",  # conta 2 = Passivo Total + PL (lado direito do balanço)
        "2.01": "PC",
        "2.01.04": "Emp_CP",
        "2.02.01": "Emp_LP",
        "2.03": "PL_bruto"
    })

    # --- DRE ---
    dre_raw = carregar_demonstracao_itr(destino, "DRE", ano)
    dre = filtrar_e_deduplicar(dre_raw, ["3.01", "3.11"])
    if not dre.empty:
        dre = normalizar_valor(dre)
    dre_pivot = pivotar(dre, {"3.01": "Receita_Liquida", "3.11": "Lucro_Liquido"})

    # --- DFC ---
    dfc_raw = carregar_demonstracao_itr(destino, "DFC", ano)
    dfc = filtrar_e_deduplicar(dfc_raw, ["6.01"])
    if not dfc.empty:
        dfc = normalizar_valor(dfc)
    dfc_pivot = pivotar(dfc, {"6.01": "FCO"})

    # Verificar se temos dados mínimos
    if bpa_pivot.empty or bpp_pivot.empty:
        log.warning(f"  {ano}: BPA ou BPP vazio, pulando ano.")
        return pd.DataFrame()

    # --- Merge ---
    # PT_bruto = PassivoMaisP_bruto - PL_bruto (passivo exigível = lado direito - PL)
    if "PassivoMaisP_bruto" in bpp_pivot.columns and "PL_bruto" in bpp_pivot.columns:
        bpp_pivot["PT_bruto"] = bpp_pivot["PassivoMaisP_bruto"] - bpp_pivot["PL_bruto"]
    else:
        bpp_pivot["PT_bruto"] = float("nan")

    df = bpa_pivot.merge(
        bpp_pivot[["CD_CVM", "DT_FIM_EXERC", "PC", "Emp_CP", "Emp_LP", "PL_bruto", "PT_bruto"]],
        on=["CD_CVM", "DT_FIM_EXERC"], how="inner"
    )
    if not dre_pivot.empty:
        df = df.merge(
            dre_pivot[["CD_CVM", "DT_FIM_EXERC", "Receita_Liquida", "Lucro_Liquido"]],
            on=["CD_CVM", "DT_FIM_EXERC"], how="left"
        )
    else:
        df["Receita_Liquida"] = float("nan")
        df["Lucro_Liquido"] = float("nan")

    if not dfc_pivot.empty:
        df = df.merge(
            dfc_pivot[["CD_CVM", "DT_FIM_EXERC", "FCO"]],
            on=["CD_CVM", "DT_FIM_EXERC"], how="left"
        )
    else:
        df["FCO"] = float("nan")

    # --- Calcular features (NaN quando denominador = 0) ---
    df["Liquidez_Corrente"] = df.apply(
        lambda r: r["AC"] / r["PC"] if pd.notna(r["PC"]) and r["PC"] != 0 else float("nan"),
        axis=1
    )

    df["Emp_CP"] = df.get("Emp_CP", pd.Series(0, index=df.index)).fillna(0)
    df["Emp_LP"] = df.get("Emp_LP", pd.Series(0, index=df.index)).fillna(0)
    df["Divida_Bruta"] = df["Emp_CP"] + df["Emp_LP"]

    df["Grau_Alavancagem"] = df.apply(
        lambda r: r["Divida_Bruta"] / r["PL_bruto"]
        if pd.notna(r["PL_bruto"]) and r["PL_bruto"] != 0 else float("nan"),
        axis=1
    )

    df["Margem_Liquida"] = df.apply(
        lambda r: r["Lucro_Liquido"] / r["Receita_Liquida"]
        if pd.notna(r.get("Receita_Liquida")) and r.get("Receita_Liquida") != 0 else float("nan"),
        axis=1
    )

    df["Giro_Ativo"] = df.apply(
        lambda r: r["Receita_Liquida"] / r["AT_bruto"]
        if pd.notna(r.get("Receita_Liquida")) and pd.notna(r["AT_bruto"]) and r["AT_bruto"] != 0
        else float("nan"),
        axis=1
    )

    # --- Trimestre_CVM ---
    df["Trimestre_CVM"] = dt_para_trimestre(df["DT_FIM_EXERC"])

    # Validação identidade contábil: AT == PassivoMaisP_bruto (conta 2 já inclui PL)
    # Fazemos o merge com PassivoMaisP_bruto para validação
    if "PassivoMaisP_bruto" in bpp_pivot.columns:
        df_val = df.merge(
            bpp_pivot[["CD_CVM", "DT_FIM_EXERC", "PassivoMaisP_bruto"]],
            on=["CD_CVM", "DT_FIM_EXERC"], how="left"
        )
        mask_valido = df_val["AT_bruto"].notna() & (df_val["AT_bruto"].abs() > 0) & df_val["PassivoMaisP_bruto"].notna()
        if mask_valido.any():
            diff = (df_val.loc[mask_valido, "AT_bruto"] - df_val.loc[mask_valido, "PassivoMaisP_bruto"]).abs()
            violacoes = (diff / df_val.loc[mask_valido, "AT_bruto"].abs() > 0.01).sum()
            pct = violacoes / mask_valido.sum() * 100
            if violacoes > 0:
                log.warning(f"  {ano}: {violacoes} violações A=P+PL ({pct:.1f}%)")

    colunas_finais = [
        "CD_CVM", "DENOM_CIA", "DT_FIM_EXERC", "Trimestre_CVM",
        "Liquidez_Corrente", "Grau_Alavancagem", "Margem_Liquida",
        "FCO", "Giro_Ativo",
        "AT_bruto", "PT_bruto", "PL_bruto"
    ]
    # Garantir que todas as colunas existem
    for col in colunas_finais:
        if col not in df.columns:
            df[col] = float("nan")

    resultado = df[colunas_finais].copy()
    log.info(f"  {ano}: {len(resultado)} registros ITR processados")
    return resultado


def calcular_variacao_fco_yoy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula Variacao_FCO como FCO_t - FCO_{t-4} (mesmo trimestre, ano anterior).
    Elimina sazonalidade estrutural comparando Q1 com Q1, Q2 com Q2, etc.
    NaN para o primeiro ano de cada empresa (sem histórico anterior).
    """
    df = df.copy()
    df["DT_FIM_EXERC"] = pd.to_datetime(df["DT_FIM_EXERC"])
    df = df.sort_values(["CD_CVM", "DT_FIM_EXERC"])

    # Criar chave de trimestre para join YoY
    df["_ano"] = df["DT_FIM_EXERC"].dt.year
    df["_mes"] = df["DT_FIM_EXERC"].dt.month

    # Self-join: empresa + mesmo mês + ano anterior
    df_anterior = df[["CD_CVM", "_ano", "_mes", "FCO"]].copy()
    df_anterior = df_anterior.rename(columns={"FCO": "FCO_anterior", "_ano": "_ano_anterior"})
    df_anterior["_ano_join"] = df_anterior["_ano_anterior"] + 1

    df = df.merge(
        df_anterior[["CD_CVM", "_ano_join", "_mes", "FCO_anterior"]],
        left_on=["CD_CVM", "_ano", "_mes"],
        right_on=["CD_CVM", "_ano_join", "_mes"],
        how="left"
    )

    df["Variacao_FCO"] = df.apply(
        lambda r: r["FCO"] - r["FCO_anterior"]
        if pd.notna(r["FCO"]) and pd.notna(r.get("FCO_anterior")) else float("nan"),
        axis=1
    )

    # Limpar colunas auxiliares
    df = df.drop(columns=["_ano", "_mes", "_ano_anterior", "_ano_join", "FCO_anterior"],
                 errors="ignore")
    return df


def rodar_pipeline_itr(ano_inicio: int, ano_fim: int) -> pd.DataFrame:
    """
    Orquestra o pipeline ITR completo para um intervalo de anos.
    Salva o dataset final em data/processed/features_itr_{ano_inicio}_{ano_fim}.parquet.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    frames = []
    for ano in range(ano_inicio, ano_fim + 1):
        try:
            destino = baixar_itr(ano)
            df_ano = calcular_features_itr(ano, destino)
            if not df_ano.empty:
                frames.append(df_ano)
        except Exception as e:
            log.error(f"Erro ao processar ITR {ano}: {e}")
            continue

    if not frames:
        log.error("Nenhum dado ITR processado.")
        return pd.DataFrame()

    df_final = pd.concat(frames, ignore_index=True)

    # Calcular Variacao_FCO YoY (precisa de múltiplos anos concatenados)
    df_final = calcular_variacao_fco_yoy(df_final)

    # Garantir unicidade de (CD_CVM, DT_FIM_EXERC)
    antes = len(df_final)
    df_final = df_final.drop_duplicates(subset=["CD_CVM", "DT_FIM_EXERC"], keep="last")
    duplicatas_removidas = antes - len(df_final)
    if duplicatas_removidas > 0:
        log.warning(f"Removidas {duplicatas_removidas} duplicatas de (CD_CVM, DT_FIM_EXERC)")

    # Validação final da identidade contábil: AT == PT_bruto + PL_bruto
    mask = df_final["AT_bruto"].notna() & (df_final["AT_bruto"].abs() > 0) & df_final["PT_bruto"].notna() & df_final["PL_bruto"].notna()
    df_valido = df_final[mask]
    if len(df_valido) > 0:
        diff = (df_valido["AT_bruto"] - (df_valido["PT_bruto"] + df_valido["PL_bruto"])).abs()
        violacoes_total = (diff / df_valido["AT_bruto"].abs() > 0.01).sum()
        pct_violacoes = violacoes_total / len(df_valido) * 100
    else:
        violacoes_total = 0
        pct_violacoes = 0.0

    # Colunas finais na ordem correta
    colunas_saida = [
        "CD_CVM", "DENOM_CIA", "DT_FIM_EXERC", "Trimestre_CVM",
        "Liquidez_Corrente", "Grau_Alavancagem", "Margem_Liquida",
        "Variacao_FCO", "Giro_Ativo",
        "AT_bruto", "PT_bruto", "PL_bruto"
    ]
    for col in colunas_saida:
        if col not in df_final.columns:
            df_final[col] = float("nan")
    df_final = df_final[colunas_saida]

    # Salvar parquet
    saida = PROCESSED_DIR / f"features_itr_{ano_inicio}_{ano_fim}.parquet"
    df_final.to_parquet(saida, index=False)

    # --- Relatório sumário ---
    n_empresas = df_final["CD_CVM"].nunique()
    trimestres = sorted(df_final["Trimestre_CVM"].dropna().unique())
    n_trimestres = len(trimestres)

    features_5 = ["Liquidez_Corrente", "Grau_Alavancagem", "Margem_Liquida",
                  "Variacao_FCO", "Giro_Ativo"]
    cobertura = {f: f"{df_final[f].notna().mean() * 100:.1f}%" for f in features_5}

    log.info("\n" + "=" * 60)
    log.info("RELATÓRIO SUMÁRIO — Pipeline ITR v2")
    log.info("=" * 60)
    log.info(f"Dataset salvo em: {saida}")
    log.info(f"Shape: {df_final.shape}")
    log.info(f"Empresas únicas: {n_empresas}")
    log.info(f"Trimestres cobertos: {n_trimestres} ({trimestres[0] if trimestres else 'N/A'} → {trimestres[-1] if trimestres else 'N/A'})")
    log.info("Cobertura por feature:")
    for feat, cob in cobertura.items():
        log.info(f"  {feat}: {cob}")
    log.info(f"Violações A=P+PL (>1%): {violacoes_total} ({pct_violacoes:.2f}%)")
    log.info("=" * 60)

    return df_final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline ITR CVM v2 — Feature Engineering Trimestral")
    parser.add_argument("--anos", nargs=2, type=int, default=[2011, 2025],
                        metavar=("ANO_INICIO", "ANO_FIM"),
                        help="Intervalo de anos (ex: 2011 2025)")
    args = parser.parse_args()

    rodar_pipeline_itr(args.anos[0], args.anos[1])
