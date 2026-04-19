import logging
import sys
from pathlib import Path

import click

from src.application.pipeline_service import PipelineService
from src.infrastructure.config import Config

logger = logging.getLogger(__name__)


@click.group("anomaly-pipeline")
def anomaly_pipeline() -> None:
    """Comandos de pipeline para ingestão e validação de dados ITR.

    Orquestra a ingestão de dados da CVM e a validação de qualidade
    dos parquets de features gerados.
    """


@anomaly_pipeline.command("ingest")
@click.option(
    "--anos-inicio",
    required=True,
    type=int,
    metavar="YYYY",
    help="Primeiro ano do intervalo de ingestão (inclusive).",
)
@click.option(
    "--anos-fim",
    required=True,
    type=int,
    metavar="YYYY",
    help="Último ano do intervalo de ingestão (inclusive).",
)
@click.option(
    "--config",
    "config_path",
    default="config.yaml",
    show_default=True,
    type=click.Path(path_type=Path),
    help="Caminho para o arquivo de configuração YAML.",
)
def ingest(anos_inicio: int, anos_fim: int, config_path: Path) -> None:
    """Executa o pipeline ITR e salva o parquet de features.

    Processa os CSVs da CVM para o intervalo de anos indicado, aplica
    feature engineering e salva o resultado em
    ``processed_dir/features_itr_{anos_inicio}_{anos_fim}.parquet``.

    Args:
        anos_inicio: Primeiro ano do intervalo de ingestão.
        anos_fim: Último ano do intervalo de ingestão.
        config_path: Caminho para o arquivo de configuração YAML.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )

    # Carregar configuração
    try:
        config = Config.from_yaml(config_path)
    except (FileNotFoundError, ValueError) as exc:
        click.echo(f"Erro ao carregar configuração: {exc}", err=True)
        sys.exit(1)

    click.echo(f"Iniciando ingestão ITR: anos {anos_inicio}–{anos_fim}")

    try:
        service = PipelineService()
        df = service.ingest(anos_inicio, anos_fim, config)
    except Exception as exc:  # noqa: BLE001
        click.echo(f"Erro durante a ingestão: {exc}", err=True)
        logger.exception("Falha na ingestão")
        sys.exit(1)

    # Relatório sumário
    output_path = (
        config.data.processed_dir
        / f"features_itr_{anos_inicio}_{anos_fim}.parquet"
    )
    n_empresas = int(df["CD_CVM"].nunique()) if "CD_CVM" in df.columns else 0
    n_trimestres = (
        int(df["Trimestre_CVM"].nunique()) if "Trimestre_CVM" in df.columns else 0
    )

    click.echo("\n=== Relatório de Ingestão ===")
    click.echo(f"  Período:      {anos_inicio}–{anos_fim}")
    click.echo(f"  Empresas:     {n_empresas}")
    click.echo(f"  Trimestres:   {n_trimestres}")
    click.echo(f"  Linhas:       {len(df)}")
    click.echo(f"  Saída:        {output_path}")
    click.echo("=============================\n")

    click.echo("Ingestão concluída com sucesso.")
    sys.exit(0)


@anomaly_pipeline.command("validate")
@click.option(
    "--input",
    "input_path",
    required=True,
    type=click.Path(path_type=Path),
    help="Caminho para o parquet de features a validar.",
)
@click.option(
    "--config",
    "config_path",
    default="config.yaml",
    show_default=True,
    type=click.Path(path_type=Path),
    help="Caminho para o arquivo de configuração YAML.",
)
def validate(input_path: Path, config_path: Path) -> None:
    """Valida a qualidade de um parquet de features ITR.

    Executa quatro verificações: schema, unicidade de (CD_CVM, DT_FIM_EXERC),
    cobertura mínima de features (>= 50%) e identidade contábil
    AT ≈ PT + PL (tolerância 1%).

    Retorna exit code 0 se aprovado, 2 se reprovado.

    Args:
        input_path: Caminho para o parquet de features.
        config_path: Caminho para o arquivo de configuração YAML.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )

    # Validar existência do arquivo de entrada
    if not input_path.exists():
        click.echo(
            f"Erro: arquivo de entrada não encontrado: {input_path}", err=True
        )
        sys.exit(1)

    # Carregar configuração
    try:
        config = Config.from_yaml(config_path)
    except (FileNotFoundError, ValueError) as exc:
        click.echo(f"Erro ao carregar configuração: {exc}", err=True)
        sys.exit(1)

    click.echo(f"Validando: {input_path}")

    try:
        service = PipelineService()
        aprovado, relatorio = service.validate(input_path, config)
    except Exception as exc:  # noqa: BLE001
        click.echo(f"Erro durante a validação: {exc}", err=True)
        logger.exception("Falha na validação")
        sys.exit(1)

    # Relatório sumário
    status = "APROVADO" if aprovado else "REPROVADO"
    click.echo(f"\n=== Relatório de Validação — {status} ===")
    click.echo(f"  Empresas:              {relatorio['n_empresas']}")
    click.echo(f"  Trimestres:            {relatorio['n_trimestres']}")
    click.echo(f"  Violações contábeis:   {relatorio['violacoes_contabeis']}")

    if relatorio["cobertura_por_feature"]:
        click.echo("  Cobertura por feature:")
        for feat, cob in relatorio["cobertura_por_feature"].items():
            click.echo(f"    {feat}: {cob * 100:.1f}%")

    if relatorio["erros"]:
        click.echo("  Erros encontrados:")
        for erro in relatorio["erros"]:
            click.echo(f"    • {erro}")

    click.echo("=" * 44 + "\n")

    if aprovado:
        click.echo("Validação aprovada.")
        sys.exit(0)
    else:
        click.echo("Validação reprovada.")
        sys.exit(2)
