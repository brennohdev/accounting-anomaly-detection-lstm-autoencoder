import logging
import sys
from pathlib import Path

import click

from src.application import train_service
from src.infrastructure.config import Config

logger = logging.getLogger(__name__)


@click.command("anomaly-train")
@click.option(
    "--features",
    required=True,
    type=click.Path(path_type=Path),
    help="Caminho para o parquet de features.",
)
@click.option(
    "--output-dir",
    required=True,
    type=click.Path(path_type=Path),
    help="Diretório de saída para artefatos da run.",
)
@click.option(
    "--config",
    "config_path",
    default="config.yaml",
    show_default=True,
    type=click.Path(path_type=Path),
    help="Caminho para o arquivo de configuração YAML.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Executa apenas 1 batch forward/backward sem salvar artefatos.",
)
@click.option(
    "--resume",
    "resume_path",
    default=None,
    type=click.Path(path_type=Path),
    help="Caminho para checkpoint existente para retomar treinamento.",
)
def anomaly_train(
    features: Path,
    output_dir: Path,
    config_path: Path,
    dry_run: bool,
    resume_path: Path | None,
) -> None:
    """Treina o LSTM Autoencoder v2 para detecção de anomalias contábeis.

    Carrega as features do parquet indicado, executa o loop de treinamento
    com early stopping e salva os artefatos (model.pt, normalization_params.pkl,
    training_metrics.json, run_metadata.json) em OUTPUT_DIR.

    Args:
        features: Caminho para o parquet de features.
        output_dir: Diretório de saída para artefatos da run.
        config_path: Caminho para o arquivo de configuração YAML.
        dry_run: Se True, executa apenas 1 batch sem salvar artefatos.
        resume_path: Caminho para checkpoint existente (opcional).
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )

    # Validar existência do arquivo de features
    if not features.exists():
        click.echo(
            f"Erro: arquivo de features não encontrado: {features}", err=True
        )
        sys.exit(1)

    # Carregar configuração
    try:
        config = Config.from_yaml(config_path)
    except (FileNotFoundError, ValueError) as exc:
        click.echo(f"Erro ao carregar configuração: {exc}", err=True)
        sys.exit(1)

    click.echo(f"Iniciando treinamento — features: {features}")
    if dry_run:
        click.echo("Modo dry-run ativado: apenas 1 batch será executado.")

    try:
        metrics = train_service.train(
            features_path=features,
            output_dir=output_dir,
            config=config,
            resume_from=resume_path,
            dry_run=dry_run,
        )
    except Exception as exc:  # noqa: BLE001
        click.echo(f"Erro durante o treinamento: {exc}", err=True)
        logger.exception("Falha no treinamento")
        sys.exit(1)

    # Exibir métricas finais
    click.echo("\n=== Métricas Finais ===")
    click.echo(f"  AUC-ROC:       {metrics['auc_roc']:.4f}")
    click.echo(
        f"  IC 95%:        [{metrics['auc_ic_low']:.4f}, {metrics['auc_ic_high']:.4f}]"
    )
    click.echo(f"  Val Loss:      {metrics['val_loss']:.6f}")
    click.echo(f"  Train Loss:    {metrics['train_loss']:.6f}")
    click.echo(f"  Melhor época:  {metrics['best_epoch']}")
    click.echo(f"  Épocas totais: {metrics['epochs_trained']}")
    click.echo("======================\n")

    click.echo("Treinamento concluído com sucesso.")
    sys.exit(0)
