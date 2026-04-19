import logging
from pathlib import Path

import pandas as pd
import torch

from src.domain.model import LSTMAutoencoderV2
from src.domain.normalizer import CompanyNormalizer

logger = logging.getLogger(__name__)


def load_features(path: Path) -> pd.DataFrame:
    """Carrega o parquet de features processadas.

    Args:
        path: Caminho para o arquivo ``.parquet`` de features.

    Returns:
        DataFrame com as features carregadas do parquet.

    Raises:
        FileNotFoundError: Se o arquivo em ``path`` não existe.

    Example:
        df = load_features(Path("data/processed/features_itr_2011_2025.parquet"))
        print(df.shape)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de features não encontrado: {path}")
    logger.info("Carregando features de %s", path)
    df = pd.read_parquet(path)
    logger.debug("Features carregadas: %d linhas, %d colunas", len(df), len(df.columns))
    return df


def save_features(df: pd.DataFrame, path: Path) -> None:
    """Salva DataFrame de features como parquet.

    Cria o diretório pai automaticamente se não existir.

    Args:
        df: DataFrame com as features a serem salvas.
        path: Caminho de destino para o arquivo ``.parquet``.

    Example:
        save_features(df, Path("data/processed/features_itr_2011_2025.parquet"))
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Salvando features em %s (%d linhas)", path, len(df))
    df.to_parquet(path, index=False)
    logger.debug("Features salvas com sucesso em %s", path)


def save_model(model: LSTMAutoencoderV2, path: Path) -> None:
    """Salva o modelo LSTM Autoencoder completo (arquitetura + pesos).

    Salva o objeto modelo completo para que possa ser carregado sem
    precisar conhecer os hiperparâmetros de arquitetura.

    Cria o diretório pai automaticamente se não existir.

    Args:
        model: Instância de ``LSTMAutoencoderV2`` cujos pesos serão salvos.
        path: Caminho de destino para o arquivo ``.pt``.

    Example:
        save_model(model, Path("data/processed/models/run_20240101/model.pt"))
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Salvando modelo em %s", path)
    # Salva arquitetura + pesos para permitir carregamento sem conhecer hiperparâmetros
    torch.save(model, path)
    logger.debug("Modelo salvo em %s", path)


def load_model(path: Path, **model_kwargs) -> LSTMAutoencoderV2:
    """Carrega um modelo LSTM Autoencoder salvo.

    Suporta dois formatos de arquivo:
    - Modelo completo (objeto torch.nn.Module): carregado diretamente.
    - Apenas state_dict: requer ``model_kwargs`` para reconstruir a arquitetura.

    Args:
        path: Caminho para o arquivo ``.pt`` com o modelo.
        **model_kwargs: Argumentos repassados ao construtor de
            ``LSTMAutoencoderV2`` quando o arquivo contém apenas state_dict
            (ex.: ``hidden_size``, ``num_layers``, ``lambda_accounting``).

    Returns:
        Instância de ``LSTMAutoencoderV2`` com os pesos carregados, em
        modo de avaliação (``model.eval()``).

    Raises:
        FileNotFoundError: Se o arquivo em ``path`` não existe.

    Example:
        model = load_model(Path("data/processed/models/run_20240101/model.pt"))
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de modelo não encontrado: {path}")
    logger.info("Carregando modelo de %s", path)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(loaded, LSTMAutoencoderV2):
        model = loaded
    else:
        # Compatibilidade retroativa: arquivo contém apenas state_dict
        model = LSTMAutoencoderV2(**model_kwargs)
        model.load_state_dict(loaded)
    model.eval()
    logger.debug("Modelo carregado e em modo eval: %s", path)
    return model


def save_normalization_params(normalizer: CompanyNormalizer, path: Path) -> None:
    """Salva os parâmetros de normalização do CompanyNormalizer.

    Delega para ``normalizer.save()``, que cria o diretório pai se necessário.

    Args:
        normalizer: Instância de ``CompanyNormalizer`` já fitada.
        path: Caminho de destino para o arquivo ``.pkl``.

    Example:
        save_normalization_params(
            normalizer,
            Path("data/processed/models/run_20240101/normalization_params.pkl"),
        )
    """
    path = Path(path)
    logger.info("Salvando parâmetros de normalização em %s", path)
    normalizer.save(path)


def load_normalization_params(path: Path) -> CompanyNormalizer:
    """Carrega os parâmetros de normalização de um arquivo pickle.

    Delega para ``CompanyNormalizer.load()``.

    Args:
        path: Caminho para o arquivo ``.pkl`` com os parâmetros.

    Returns:
        Instância de ``CompanyNormalizer`` com os parâmetros carregados.

    Raises:
        FileNotFoundError: Se o arquivo em ``path`` não existe.

    Example:
        normalizer = load_normalization_params(
            Path("data/processed/models/run_20240101/normalization_params.pkl")
        )
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo de parâmetros de normalização não encontrado: {path}"
        )
    logger.info("Carregando parâmetros de normalização de %s", path)
    return CompanyNormalizer.load(path)
