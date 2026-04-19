import dataclasses
import json
import logging
import sys
from pathlib import Path

import click

from src.application.inference_service import AnomalyDetector
from src.infrastructure.config import Config
from src.infrastructure.repositories import load_features

logger = logging.getLogger(__name__)


@click.command("anomaly-score")
@click.option("--cd-cvm", required=True, type=int, help="Código CVM da empresa.")
@click.option(
    "--features",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Caminho para o parquet de features.",
)
@click.option(
    "--model-dir",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Diretório contendo model.pt e normalization_params.pkl.",
)
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(path_type=Path),
    help="Caminho para config.yaml alternativo.",
)
def anomaly_score(
    cd_cvm: int,
    features: Path,
    model_dir: Path,
    config_path: Path | None,
) -> None:
    """Calcula o score de anomalia para uma empresa específica.

    Carrega as features do parquet, instancia o AnomalyDetector com os
    artefatos em model_dir e imprime o resultado como JSON no stdout.

    Args:
        cd_cvm: Código CVM da empresa a ser avaliada.
        features: Caminho para o parquet de features processadas.
        model_dir: Diretório com model.pt e normalization_params.pkl.
        config_path: Caminho opcional para config.yaml alternativo.

    Example:
        anomaly-score --cd-cvm 19348 --features data/processed/features.parquet
            --model-dir data/processed/models/run_20240101_120000
    """
    logging.basicConfig(level=logging.INFO)

    try:
        if config_path is not None:
            Config.from_yaml(config_path)

        df = load_features(features)

        detector = AnomalyDetector(
            model_path=model_dir / "model.pt",
            norm_params_path=model_dir / "normalization_params.pkl",
        )

        result = detector.score(cd_cvm, df)
        result_dict = dataclasses.asdict(result)
        click.echo(json.dumps(result_dict, indent=2))

    except (FileNotFoundError, KeyError, ValueError) as exc:
        logger.error("Erro ao calcular score: %s", exc)
        click.echo(f"Erro: {exc}", err=True)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        logger.error("Erro inesperado: %s", exc)
        click.echo(f"Erro inesperado: {exc}", err=True)
        sys.exit(1)


@click.command("anomaly-rank")
@click.option(
    "--features",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Caminho para o parquet de features.",
)
@click.option(
    "--model-dir",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Diretório contendo model.pt e normalization_params.pkl.",
)
@click.option(
    "--output",
    required=True,
    type=click.Path(path_type=Path),
    help="Caminho de saída para o CSV de ranking.",
)
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(path_type=Path),
    help="Caminho para config.yaml alternativo.",
)
def anomaly_rank(
    features: Path,
    model_dir: Path,
    output: Path,
    config_path: Path | None,
) -> None:
    """Calcula e ordena scores de anomalia para todas as empresas elegíveis.

    Instancia o AnomalyDetector, calcula o ranking completo e salva como CSV
    em --output. Exibe um sumário com as top 10 empresas no stdout.

    Args:
        features: Caminho para o parquet de features processadas.
        model_dir: Diretório com model.pt e normalization_params.pkl.
        output: Caminho de saída para o arquivo CSV de ranking.
        config_path: Caminho opcional para config.yaml alternativo.

    Example:
        anomaly-rank --features data/processed/features.parquet
            --model-dir data/processed/models/run_20240101_120000
            --output data/processed/ranking.csv
    """
    logging.basicConfig(level=logging.INFO)

    try:
        if config_path is not None:
            Config.from_yaml(config_path)

        df = load_features(features)

        detector = AnomalyDetector(
            model_path=model_dir / "model.pt",
            norm_params_path=model_dir / "normalization_params.pkl",
        )

        ranking = detector.rank(df)

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        ranking.to_csv(output, index=False)
        logger.info("Ranking salvo em %s (%d empresas)", output, len(ranking))

        click.echo(f"Ranking salvo em: {output}")
        click.echo(f"Total de empresas avaliadas: {len(ranking)}")
        click.echo("\nTop 10 empresas por score de anomalia:")
        click.echo(
            ranking.head(10).to_string(
                index=False,
                columns=["rank", "cd_cvm", "denom_cia", "score_anomalia", "is_anomaly"],
            )
        )

    except (FileNotFoundError, ValueError) as exc:
        logger.error("Erro ao calcular ranking: %s", exc)
        click.echo(f"Erro: {exc}", err=True)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        logger.error("Erro inesperado: %s", exc)
        click.echo(f"Erro inesperado: {exc}", err=True)
        sys.exit(1)
