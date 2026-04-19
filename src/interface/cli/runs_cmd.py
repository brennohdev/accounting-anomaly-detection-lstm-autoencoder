import logging
import sys
from pathlib import Path

import click

from src.infrastructure import experiment

logger = logging.getLogger(__name__)


@click.group("anomaly-runs")
def anomaly_runs() -> None:
    """Gerencia e compara runs de treinamento do modelo de anomalias.

    Example:
        anomaly-runs list --models-dir data/processed/models
        anomaly-runs compare --run-a data/processed/models/run_A
            --run-b data/processed/models/run_B
    """


@anomaly_runs.command("list")
@click.option(
    "--models-dir",
    default="data/processed/models",
    type=click.Path(path_type=Path),
    show_default=True,
    help="Diretório raiz onde as runs estão armazenadas.",
)
def list_runs(models_dir: Path) -> None:
    """Lista todas as runs disponíveis com run_id, timestamp e AUC-ROC.

    Exibe uma tabela formatada com as runs encontradas em models_dir,
    ordenadas da mais recente para a mais antiga.

    Args:
        models_dir: Diretório raiz contendo os subdiretórios run_*.

    Example:
        anomaly-runs list --models-dir data/processed/models
    """
    logging.basicConfig(level=logging.INFO)

    try:
        runs = experiment.list_runs(Path(models_dir))

        if not runs:
            click.echo(f"Nenhuma run encontrada em: {models_dir}")
            return

        click.echo(f"Runs encontradas em {models_dir} ({len(runs)} total):\n")

        # Cabeçalho da tabela
        header = f"{'run_id':<35} {'timestamp_start':<22} {'auc_roc':>8}"
        separator = "-" * len(header)
        click.echo(header)
        click.echo(separator)

        for run in runs:
            auc_roc = run.get("auc_roc")
            auc_str = f"{auc_roc:.4f}" if auc_roc is not None else "  N/A  "
            click.echo(
                f"{run['run_id']:<35} {run['timestamp_start']:<22} {auc_str:>8}"
            )

    except Exception as exc:  # noqa: BLE001
        logger.error("Erro ao listar runs: %s", exc)
        click.echo(f"Erro: {exc}", err=True)
        sys.exit(1)


@anomaly_runs.command("compare")
@click.option(
    "--run-a",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Diretório da primeira run.",
)
@click.option(
    "--run-b",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Diretório da segunda run.",
)
def compare_runs(run_a: Path, run_b: Path) -> None:
    """Compara parâmetros e métricas entre duas runs.

    Carrega os run_metadata.json de ambas as runs e exibe um diff
    de parâmetros de configuração e métricas de avaliação.

    Args:
        run_a: Diretório da primeira run (contendo run_metadata.json).
        run_b: Diretório da segunda run (contendo run_metadata.json).

    Example:
        anomaly-runs compare
            --run-a data/processed/models/run_20240101_120000
            --run-b data/processed/models/run_20240102_090000
    """
    logging.basicConfig(level=logging.INFO)

    try:
        diff = experiment.compare_runs(Path(run_a), Path(run_b))

        click.echo(f"Comparação: {diff['run_a']}  vs  {diff['run_b']}\n")

        # Diff de configuração
        config_diff = diff.get("config_diff", {})
        click.echo("=== Diferenças de Configuração ===")
        if config_diff:
            col_w = max((len(k) for k in config_diff), default=10)
            click.echo(
                f"  {'Parâmetro':<{col_w}}  {'run_a':>20}  {'run_b':>20}"
            )
            click.echo("  " + "-" * (col_w + 44))
            for key, vals in sorted(config_diff.items()):
                click.echo(
                    f"  {key:<{col_w}}  {str(vals['run_a']):>20}  {str(vals['run_b']):>20}"
                )
        else:
            click.echo("  (sem diferenças)")

        click.echo()

        # Diff de métricas
        metrics_diff = diff.get("metrics_diff", {})
        click.echo("=== Diferenças de Métricas ===")
        if metrics_diff:
            col_w = max((len(k) for k in metrics_diff), default=10)
            click.echo(
                f"  {'Métrica':<{col_w}}  {'run_a':>20}  {'run_b':>20}"
            )
            click.echo("  " + "-" * (col_w + 44))
            for key, vals in sorted(metrics_diff.items()):
                click.echo(
                    f"  {key:<{col_w}}  {str(vals['run_a']):>20}  {str(vals['run_b']):>20}"
                )
        else:
            click.echo("  (sem diferenças)")

    except FileNotFoundError as exc:
        logger.error("Arquivo não encontrado: %s", exc)
        click.echo(f"Erro: {exc}", err=True)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        logger.error("Erro inesperado ao comparar runs: %s", exc)
        click.echo(f"Erro inesperado: {exc}", err=True)
        sys.exit(1)
