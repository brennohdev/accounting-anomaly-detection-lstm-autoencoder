import pytest
import yaml
from pathlib import Path

from src.infrastructure.config import Config, DataConfig, ModelConfig, TrainingConfig, SplitsConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_config(tmp_path: Path, data: dict) -> Path:
    """Escreve um config.yaml em tmp_path e retorna o caminho."""
    cfg_path = tmp_path / "config.yaml"
    with cfg_path.open("w") as fh:
        yaml.safe_dump(data, fh)
    return cfg_path


_VALID_CONFIG = {
    "data": {
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
        "models_dir": "data/processed/models",
    },
    "model": {
        "hidden_size": 64,
        "num_layers": 2,
        "dropout": 0.1,
        "lambda_accounting": 0.1,
    },
    "training": {
        "seq_len": 12,
        "batch_size": 32,
        "epochs": 100,
        "seed": 42,
        "early_stopping_patience": 10,
        "learning_rate": 0.001,
    },
    "splits": {
        "train_end": "2021-Q4",
        "val_end": "2022-Q4",
    },
}


# ---------------------------------------------------------------------------
# Testes
# ---------------------------------------------------------------------------


def test_load_valid_config(tmp_path):
    """Carrega config.yaml válido e verifica valores."""
    cfg_path = _write_config(tmp_path, _VALID_CONFIG)
    cfg = Config.from_yaml(cfg_path)

    assert isinstance(cfg.data, DataConfig)
    assert cfg.data.raw_dir == Path("data/raw")
    assert cfg.data.processed_dir == Path("data/processed")
    assert cfg.data.models_dir == Path("data/processed/models")

    assert isinstance(cfg.model, ModelConfig)
    assert cfg.model.hidden_size == 64
    assert cfg.model.num_layers == 2
    assert cfg.model.dropout == pytest.approx(0.1)
    assert cfg.model.lambda_accounting == pytest.approx(0.1)

    assert isinstance(cfg.training, TrainingConfig)
    assert cfg.training.seq_len == 12
    assert cfg.training.epochs == 100
    assert cfg.training.seed == 42

    assert isinstance(cfg.splits, SplitsConfig)
    assert cfg.splits.train_end == "2021-Q4"
    assert cfg.splits.val_end == "2022-Q4"


def test_missing_required_field_raises_value_error(tmp_path):
    """Remove raw_dir e verifica que ValueError é lançado com mensagem descritiva."""
    bad_config = {
        "data": {
            # raw_dir ausente
            "processed_dir": "data/processed",
            "models_dir": "data/processed/models",
        }
    }
    cfg_path = _write_config(tmp_path, bad_config)

    with pytest.raises(ValueError, match="raw_dir"):
        Config.from_yaml(cfg_path)


def test_file_not_found_raises(tmp_path):
    """Arquivo inexistente lança FileNotFoundError."""
    nonexistent = tmp_path / "nao_existe.yaml"
    with pytest.raises(FileNotFoundError):
        Config.from_yaml(nonexistent)


def test_to_yaml_roundtrip(tmp_path):
    """Serializa e recarrega, verifica equivalência dos valores."""
    cfg_path = _write_config(tmp_path, _VALID_CONFIG)
    cfg_original = Config.from_yaml(cfg_path)

    output_path = tmp_path / "config_backup.yaml"
    cfg_original.to_yaml(output_path)

    cfg_reloaded = Config.from_yaml(output_path)

    assert cfg_reloaded.data.raw_dir == cfg_original.data.raw_dir
    assert cfg_reloaded.data.processed_dir == cfg_original.data.processed_dir
    assert cfg_reloaded.data.models_dir == cfg_original.data.models_dir
    assert cfg_reloaded.model.hidden_size == cfg_original.model.hidden_size
    assert cfg_reloaded.model.num_layers == cfg_original.model.num_layers
    assert cfg_reloaded.model.dropout == pytest.approx(cfg_original.model.dropout)
    assert cfg_reloaded.training.epochs == cfg_original.training.epochs
    assert cfg_reloaded.training.seed == cfg_original.training.seed
    assert cfg_reloaded.splits.train_end == cfg_original.splits.train_end
    assert cfg_reloaded.splits.val_end == cfg_original.splits.val_end
