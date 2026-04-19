import logging
from pathlib import Path

import pandas as pd

from src.domain.pipeline_itr import rodar_pipeline_itr
from src.infrastructure import repositories
from src.infrastructure.config import Config

logger = logging.getLogger(__name__)

# Colunas obrigatórias no schema do parquet de features
_REQUIRED_COLUMNS = [
    "CD_CVM",
    "DENOM_CIA",
    "DT_FIM_EXERC",
    "Trimestre_CVM",
    "Liquidez_Corrente",
    "Grau_Alavancagem",
    "Margem_Liquida",
    "Variacao_FCO",
    "Giro_Ativo",
    "AT_bruto",
    "PT_bruto",
    "PL_bruto",
]

# Features para verificação de cobertura mínima (50% não-nulos)
_FEATURE_COLUMNS = [
    "Liquidez_Corrente",
    "Grau_Alavancagem",
    "Margem_Liquida",
    "Variacao_FCO",
    "Giro_Ativo",
]

# Tolerância para identidade contábil AT ≈ PT + PL
_ACCOUNTING_TOLERANCE = 0.01


class PipelineService:
    """Orquestra ingestão e validação do pipeline de features ITR.

    Delega o processamento para ``rodar_pipeline_itr`` (domínio) e
    operações de I/O para ``repositories`` (infraestrutura).

    Example:
        service = PipelineService()
        df = service.ingest(2020, 2023, config)
        ok, report = service.validate(Path("data/processed/features_itr_2020_2023.parquet"), config)
    """

    def ingest(self, anos_inicio: int, anos_fim: int, config: Config) -> pd.DataFrame:
        """Executa o pipeline ITR e salva o parquet resultante.

        Delega para ``rodar_pipeline_itr(anos_inicio, anos_fim)`` e salva
        o DataFrame resultante em
        ``config.data.processed_dir/features_itr_{anos_inicio}_{anos_fim}.parquet``.
        Cria o diretório de saída se não existir.

        Args:
            anos_inicio: Primeiro ano do intervalo de ingestão (inclusive).
            anos_fim: Último ano do intervalo de ingestão (inclusive).
            config: Objeto de configuração com caminhos e parâmetros.

        Returns:
            DataFrame com as features ITR processadas para o intervalo
            de anos solicitado.

        Example:
            service = PipelineService()
            df = service.ingest(2020, 2023, config)
            print(df.shape)
        """
        logger.info(
            "Iniciando ingestão ITR: anos %d–%d", anos_inicio, anos_fim
        )

        df = rodar_pipeline_itr(anos_inicio, anos_fim)

        output_path = (
            config.data.processed_dir
            / f"features_itr_{anos_inicio}_{anos_fim}.parquet"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        repositories.save_features(df, output_path)

        logger.info(
            "Ingestão concluída: %d linhas salvas em %s", len(df), output_path
        )
        return df

    def validate(self, input_path: Path, config: Config) -> tuple[bool, dict]:
        """Valida a qualidade de um parquet de features ITR.

        Carrega o parquet via ``repositories.load_features`` e executa
        quatro verificações de qualidade:

        1. **Schema**: todas as colunas obrigatórias estão presentes.
        2. **Unicidade**: ``(CD_CVM, DT_FIM_EXERC)`` é único.
        3. **Cobertura mínima**: cada feature tem >= 50% de valores não-nulos.
        4. **Identidade contábil**: ``AT_bruto ≈ PT_bruto + PL_bruto``
           (tolerância de 1%).

        Args:
            input_path: Caminho para o arquivo ``.parquet`` de features.
            config: Objeto de configuração (reservado para uso futuro).

        Returns:
            Tupla ``(aprovado, relatório)`` onde:

            - ``aprovado`` é ``True`` se todas as validações passaram,
              ``False`` caso contrário.
            - ``relatório`` é um ``dict`` com as chaves:
              ``n_empresas``, ``n_trimestres``, ``cobertura_por_feature``,
              ``violacoes_contabeis``, ``erros``.

        Example:
            service = PipelineService()
            ok, report = service.validate(
                Path("data/processed/features_itr_2020_2023.parquet"), config
            )
            if not ok:
                print(report["erros"])
        """
        logger.info("Iniciando validação de %s", input_path)

        erros: list[str] = []

        df = repositories.load_features(input_path)

        # 1. Validação de schema
        colunas_ausentes = [c for c in _REQUIRED_COLUMNS if c not in df.columns]
        if colunas_ausentes:
            erros.append(f"Colunas ausentes: {colunas_ausentes}")
            logger.warning("Schema inválido — colunas ausentes: %s", colunas_ausentes)

        # Métricas básicas
        n_empresas = int(df["CD_CVM"].nunique()) if "CD_CVM" in df.columns else 0
        n_trimestres = (
            int(df["Trimestre_CVM"].nunique()) if "Trimestre_CVM" in df.columns else 0
        )

        # 2. Unicidade de (CD_CVM, DT_FIM_EXERC)
        if "CD_CVM" in df.columns and "DT_FIM_EXERC" in df.columns:
            n_duplicatas = int(
                df.duplicated(subset=["CD_CVM", "DT_FIM_EXERC"]).sum()
            )
            if n_duplicatas > 0:
                erros.append(
                    f"Unicidade violada: {n_duplicatas} duplicatas em (CD_CVM, DT_FIM_EXERC)"
                )
                logger.warning(
                    "Unicidade violada: %d duplicatas em (CD_CVM, DT_FIM_EXERC)",
                    n_duplicatas,
                )

        # 3. Cobertura mínima por feature (>= 50% não-nulos)
        cobertura_por_feature: dict[str, float] = {}
        for feat in _FEATURE_COLUMNS:
            if feat in df.columns:
                cobertura = float(df[feat].notna().mean())
                cobertura_por_feature[feat] = round(cobertura, 4)
                if cobertura < 0.5:
                    erros.append(
                        f"Cobertura insuficiente para '{feat}': "
                        f"{cobertura * 100:.1f}% (mínimo 50%)"
                    )
                    logger.warning(
                        "Cobertura insuficiente para '%s': %.1f%%", feat, cobertura * 100
                    )

        # 4. Identidade contábil: AT_bruto ≈ PT_bruto + PL_bruto (tolerância 1%)
        violacoes_contabeis = 0
        if all(c in df.columns for c in ("AT_bruto", "PT_bruto", "PL_bruto")):
            mask = (
                df["AT_bruto"].notna()
                & (df["AT_bruto"].abs() > 0)
                & df["PT_bruto"].notna()
                & df["PL_bruto"].notna()
            )
            df_valido = df[mask]
            if len(df_valido) > 0:
                diff = (
                    df_valido["AT_bruto"]
                    - (df_valido["PT_bruto"] + df_valido["PL_bruto"])
                ).abs()
                violacoes_contabeis = int(
                    (diff / df_valido["AT_bruto"].abs() > _ACCOUNTING_TOLERANCE).sum()
                )
                if violacoes_contabeis > 0:
                    pct = violacoes_contabeis / len(df_valido) * 100
                    logger.warning(
                        "Identidade contábil: %d violações (%.1f%%)",
                        violacoes_contabeis,
                        pct,
                    )

        aprovado = len(erros) == 0
        relatorio = {
            "n_empresas": n_empresas,
            "n_trimestres": n_trimestres,
            "cobertura_por_feature": cobertura_por_feature,
            "violacoes_contabeis": violacoes_contabeis,
            "erros": erros,
        }

        if aprovado:
            logger.info(
                "Validação aprovada: %d empresas, %d trimestres", n_empresas, n_trimestres
            )
        else:
            logger.warning("Validação reprovada: %d erro(s) encontrado(s)", len(erros))

        return aprovado, relatorio
