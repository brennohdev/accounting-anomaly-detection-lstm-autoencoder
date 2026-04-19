import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

_REQUIRED_DATA_FIELDS = ("raw_dir", "processed_dir", "models_dir")


@dataclass
class DataConfig:
    """Configuração de caminhos de dados.

    Attributes:
        raw_dir: Diretório com CSVs brutos da CVM.
        processed_dir: Diretório com parquets processados.
        models_dir: Diretório com artefatos de modelos treinados.
    """

    raw_dir: Path
    processed_dir: Path
    models_dir: Path


@dataclass
class ModelConfig:
    """Hiperparâmetros da arquitetura do modelo.

    Attributes:
        hidden_size: Tamanho do estado oculto do LSTM.
        num_layers: Número de camadas LSTM empilhadas.
        dropout: Taxa de dropout entre camadas.
        lambda_accounting: Peso da penalidade contábil na custom loss.
    """

    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    lambda_accounting: float = 0.1


@dataclass
class TrainingConfig:
    """Parâmetros de treinamento.

    Attributes:
        seq_len: Comprimento da janela temporal (trimestres).
        batch_size: Tamanho do batch de treinamento.
        epochs: Número máximo de épocas.
        seed: Seed para reprodutibilidade.
        early_stopping_patience: Épocas sem melhora antes de parar.
        learning_rate: Taxa de aprendizado do otimizador.
    """

    seq_len: int = 12
    batch_size: int = 32
    epochs: int = 100
    seed: int = 42
    early_stopping_patience: int = 10
    learning_rate: float = 1e-3


@dataclass
class SplitsConfig:
    """Splits temporais para treino e validação.

    Attributes:
        train_end: Último trimestre do conjunto de treino (inclusive), formato YYYY-QN.
        val_end: Último trimestre do conjunto de validação (inclusive), formato YYYY-QN.
    """

    train_end: str = "2021-Q4"
    val_end: str = "2022-Q4"


@dataclass
class Config:
    """Configuração completa do projeto.

    Agrega todas as sub-configurações e fornece métodos de serialização/desserialização.

    Attributes:
        data: Configuração de caminhos de dados (obrigatória).
        model: Hiperparâmetros do modelo (opcional, usa padrões).
        training: Parâmetros de treinamento (opcional, usa padrões).
        splits: Splits temporais (opcional, usa padrões).

    Example:
        cfg = Config.from_yaml()
        print(cfg.model.hidden_size)  # 64
    """

    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    splits: SplitsConfig = field(default_factory=SplitsConfig)

    @classmethod
    def from_yaml(cls, path: Path = Path("config.yaml")) -> "Config":
        """Carrega config.yaml e retorna Config validado.

        Args:
            path: Caminho para o arquivo YAML. Padrão: ``config.yaml`` na raiz.

        Returns:
            Config com todos os campos validados e tipados.

        Raises:
            FileNotFoundError: Se o arquivo em ``path`` não existe.
            ValueError: Se um parâmetro obrigatório da seção ``data`` está ausente
                ou se um valor tem tipo incompatível.

        Example:
            cfg = Config.from_yaml(Path("config.yaml"))
            print(cfg.training.seed)  # 42
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Arquivo de configuração não encontrado: {path}")

        logger.debug("Carregando configuração de %s", path)
        with path.open("r", encoding="utf-8") as fh:
            raw: dict = yaml.safe_load(fh) or {}

        data_section = raw.get("data", {})
        for required_field in _REQUIRED_DATA_FIELDS:
            if required_field not in data_section or data_section[required_field] is None:
                raise ValueError(
                    f"Parâmetro obrigatório ausente na seção 'data': '{required_field}'"
                )

        try:
            data_cfg = DataConfig(
                raw_dir=Path(data_section["raw_dir"]),
                processed_dir=Path(data_section["processed_dir"]),
                models_dir=Path(data_section["models_dir"]),
            )
        except (TypeError, KeyError) as exc:
            raise ValueError(f"Tipo inválido na seção 'data': {exc}") from exc

        model_cfg = _parse_model_config(raw.get("model", {}))
        training_cfg = _parse_training_config(raw.get("training", {}))
        splits_cfg = _parse_splits_config(raw.get("splits", {}))

        cfg = cls(data=data_cfg, model=model_cfg, training=training_cfg, splits=splits_cfg)
        logger.info("Configuração carregada de %s", path)
        return cfg

    def to_yaml(self, path: Path) -> None:
        """Serializa a configuração para YAML.

        Args:
            path: Caminho de destino para o arquivo YAML.

        Example:
            cfg = Config.from_yaml()
            cfg.to_yaml(Path("config_backup.yaml"))
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        raw = asdict(self)
        # Converter Path → str para serialização YAML
        raw["data"]["raw_dir"] = str(raw["data"]["raw_dir"])
        raw["data"]["processed_dir"] = str(raw["data"]["processed_dir"])
        raw["data"]["models_dir"] = str(raw["data"]["models_dir"])

        with path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(raw, fh, default_flow_style=False, allow_unicode=True, sort_keys=False)

        logger.info("Configuração salva em %s", path)


# ---------------------------------------------------------------------------
# Helpers de parsing com validação de tipos
# ---------------------------------------------------------------------------


def _parse_model_config(section: dict) -> ModelConfig:
    """Constrói ModelConfig a partir de um dicionário YAML.

    Args:
        section: Dicionário com os valores da seção ``model``.

    Returns:
        ModelConfig com valores do YAML ou padrões.

    Raises:
        ValueError: Se algum valor tem tipo incompatível.
    """
    defaults = ModelConfig()
    try:
        return ModelConfig(
            hidden_size=int(section.get("hidden_size", defaults.hidden_size)),
            num_layers=int(section.get("num_layers", defaults.num_layers)),
            dropout=float(section.get("dropout", defaults.dropout)),
            lambda_accounting=float(
                section.get("lambda_accounting", defaults.lambda_accounting)
            ),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Tipo inválido na seção 'model': {exc}") from exc


def _parse_training_config(section: dict) -> TrainingConfig:
    """Constrói TrainingConfig a partir de um dicionário YAML.

    Args:
        section: Dicionário com os valores da seção ``training``.

    Returns:
        TrainingConfig com valores do YAML ou padrões.

    Raises:
        ValueError: Se algum valor tem tipo incompatível.
    """
    defaults = TrainingConfig()
    try:
        return TrainingConfig(
            seq_len=int(section.get("seq_len", defaults.seq_len)),
            batch_size=int(section.get("batch_size", defaults.batch_size)),
            epochs=int(section.get("epochs", defaults.epochs)),
            seed=int(section.get("seed", defaults.seed)),
            early_stopping_patience=int(
                section.get("early_stopping_patience", defaults.early_stopping_patience)
            ),
            learning_rate=float(section.get("learning_rate", defaults.learning_rate)),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Tipo inválido na seção 'training': {exc}") from exc


def _parse_splits_config(section: dict) -> SplitsConfig:
    """Constrói SplitsConfig a partir de um dicionário YAML.

    Args:
        section: Dicionário com os valores da seção ``splits``.

    Returns:
        SplitsConfig com valores do YAML ou padrões.

    Raises:
        ValueError: Se algum valor tem tipo incompatível.
    """
    defaults = SplitsConfig()
    try:
        return SplitsConfig(
            train_end=str(section.get("train_end", defaults.train_end)),
            val_end=str(section.get("val_end", defaults.val_end)),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Tipo inválido na seção 'splits': {exc}") from exc
