import numpy as np
import pandas as pd
import pytest
import yaml
from hypothesis import HealthCheck, settings

from src.infrastructure.config import Config

settings.register_profile(
    "ci", max_examples=50, suppress_health_check=[HealthCheck.too_slow]
)
settings.load_profile("ci")

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

_FEATURE_COLS = [
    "Liquidez_Corrente",
    "Grau_Alavancagem",
    "Margem_Liquida",
    "Variacao_FCO",
    "Giro_Ativo",
    "AT_bruto",
    "PT_bruto",
    "PL_bruto",
]

_CD_CVMS = [1001, 1002, 1003]

# 20 trimestres: 2018-Q1 … 2022-Q4
_TRIMESTRES = [
    f"{ano}-Q{q}"
    for ano in range(2018, 2023)
    for q in range(1, 5)
]  # 5 anos × 4 trimestres = 20


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_features_df() -> pd.DataFrame:
    """DataFrame sintético com 3 empresas × 20 trimestres.

    Empresas: CD_CVM 1001, 1002, 1003
    Trimestres: 2018-Q1 até 2022-Q4 (20 trimestres)
    Features: valores aleatórios positivos sem NaN
    Inclui: CD_CVM, DENOM_CIA, DT_FIM_EXERC, Trimestre_CVM,
            Liquidez_Corrente, Grau_Alavancagem, Margem_Liquida,
            Variacao_FCO, Giro_Ativo, AT_bruto, PT_bruto, PL_bruto
    """
    rng = np.random.default_rng(42)
    rows = []
    for cd_cvm in _CD_CVMS:
        for trimestre in _TRIMESTRES:
            ano, q = trimestre.split("-Q")
            mes = int(q) * 3
            dt_fim = f"{ano}-{mes:02d}-{28 if mes == 2 else 30}"
            row = {
                "CD_CVM": cd_cvm,
                "DENOM_CIA": f"Empresa {cd_cvm}",
                "DT_FIM_EXERC": dt_fim,
                "Trimestre_CVM": trimestre,
            }
            # Valores positivos para evitar divisão por zero em ratios
            at = rng.uniform(1_000, 10_000)
            pt = rng.uniform(500, at * 0.8)
            pl = at - pt + rng.uniform(-50, 50)
            row["AT_bruto"] = at
            row["PT_bruto"] = pt
            row["PL_bruto"] = pl
            row["Liquidez_Corrente"] = rng.uniform(0.5, 3.0)
            row["Grau_Alavancagem"] = rng.uniform(0.1, 2.0)
            row["Margem_Liquida"] = rng.uniform(-0.2, 0.3)
            row["Variacao_FCO"] = rng.uniform(-0.5, 0.5)
            row["Giro_Ativo"] = rng.uniform(0.1, 1.5)
            rows.append(row)

    df = pd.DataFrame(rows)
    assert df.isnull().sum().sum() == 0, "synthetic_features_df não deve ter NaN"
    return df


@pytest.fixture
def default_config(tmp_path) -> Config:
    """Config com caminhos apontando para tmp_path."""
    cfg_data = {
        "data": {
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
            "models_dir": str(tmp_path / "models"),
        },
        "model": {
            "hidden_size": 32,
            "num_layers": 1,
            "dropout": 0.0,
            "lambda_accounting": 0.0,
        },
        "training": {
            "seq_len": 12,
            "batch_size": 8,
            "epochs": 2,
            "seed": 42,
            "early_stopping_patience": 5,
            "learning_rate": 0.001,
        },
        "splits": {
            "train_end": "2021-Q4",
            "val_end": "2022-Q4",
        },
    }
    cfg_path = tmp_path / "config.yaml"
    with cfg_path.open("w") as fh:
        yaml.safe_dump(cfg_data, fh)
    return Config.from_yaml(cfg_path)


@pytest.fixture
def trained_detector(tmp_path, synthetic_features_df, default_config):
    """AnomalyDetector com modelo treinado em dados sintéticos.

    Treina um modelo com epochs=2 para ser rápido nos testes.
    Salva artefatos em tmp_path/models/run_test/
    Retorna AnomalyDetector instanciado com esses artefatos.
    """
    import pandas as pd
    from pathlib import Path

    from src.application.train_service import train
    from src.application.inference_service import AnomalyDetector

    features_path = tmp_path / "features.parquet"
    synthetic_features_df.to_parquet(features_path, index=False)

    output_dir = tmp_path / "models"
    output_dir.mkdir(parents=True, exist_ok=True)

    train(
        features_path=features_path,
        output_dir=output_dir,
        config=default_config,
    )

    # Encontrar o diretório da run criada
    run_dirs = sorted(output_dir.iterdir())
    assert run_dirs, "Nenhum diretório de run encontrado após treinamento"
    run_dir = run_dirs[0]

    detector = AnomalyDetector(
        model_path=run_dir / "model.pt",
        norm_params_path=run_dir / "normalization_params.pkl",
    )
    return detector
