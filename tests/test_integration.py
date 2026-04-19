import pytest

from src.application.train_service import train
from src.application.inference_service import AnomalyDetector


def test_full_pipeline_end_to_end(tmp_path, synthetic_features_df, default_config):
    """
    Testa o pipeline completo:
    1. Salva features sintéticas como parquet
    2. Executa train() com 3 empresas × 20 trimestres
    3. Verifica que artefatos foram criados (model.pt, normalization_params.pkl, run_metadata.json)
    4. Instancia AnomalyDetector com os artefatos
    5. Chama detector.score() para uma empresa → verifica que score é float >= 0
    6. Chama detector.rank() → verifica schema correto e ordenação decrescente
    """
    # 1. Salvar features sintéticas como parquet
    features_path = tmp_path / "features.parquet"
    synthetic_features_df.to_parquet(features_path, index=False)

    output_dir = tmp_path / "models"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 2. Executar train() com 3 empresas × 20 trimestres
    metrics = train(
        features_path=features_path,
        output_dir=output_dir,
        config=default_config,
    )
    assert isinstance(metrics, dict)

    # 3. Verificar que artefatos foram criados
    run_dirs = sorted(output_dir.iterdir())
    assert run_dirs, "Nenhum diretório de run encontrado após treinamento"
    run_dir = run_dirs[0]

    assert (run_dir / "model.pt").exists(), "model.pt não encontrado"
    assert (run_dir / "normalization_params.pkl").exists(), "normalization_params.pkl não encontrado"
    assert (run_dir / "run_metadata.json").exists(), "run_metadata.json não encontrado"

    # 4. Instanciar AnomalyDetector com os artefatos
    detector = AnomalyDetector(
        model_path=run_dir / "model.pt",
        norm_params_path=run_dir / "normalization_params.pkl",
    )

    # 5. Chamar detector.score() para uma empresa → score é float >= 0
    cd_cvm = int(synthetic_features_df["CD_CVM"].iloc[0])
    result = detector.score(cd_cvm=cd_cvm, features_df=synthetic_features_df)

    assert isinstance(result.score_anomalia, float), "score_anomalia deve ser float"
    assert result.score_anomalia >= 0.0, "score_anomalia deve ser >= 0"

    # 6. Chamar detector.rank() → schema correto e ordenação decrescente
    ranking = detector.rank(synthetic_features_df)

    expected_cols = {"cd_cvm", "denom_cia", "score_anomalia", "rank", "is_anomaly", "feature_principal"}
    assert expected_cols.issubset(set(ranking.columns)), (
        f"Colunas ausentes no ranking: {expected_cols - set(ranking.columns)}"
    )

    scores = ranking["score_anomalia"].tolist()
    assert scores == sorted(scores, reverse=True), "ranking deve estar ordenado por score_anomalia decrescente"

    assert list(ranking["rank"]) == list(range(1, len(ranking) + 1)), "rank deve começar em 1 e ser sequencial"


def test_anomaly_detector_score_schema(trained_detector, synthetic_features_df):
    """Verifica que score() retorna AnomalyResult com todos os campos esperados."""
    from src.domain.entities import AnomalyResult

    cd_cvm = int(synthetic_features_df["CD_CVM"].iloc[0])
    result = trained_detector.score(cd_cvm=cd_cvm, features_df=synthetic_features_df)

    assert isinstance(result, AnomalyResult)
    assert isinstance(result.cd_cvm, int)
    assert isinstance(result.denom_cia, str)
    assert isinstance(result.score_anomalia, float)
    assert result.score_anomalia >= 0.0
    assert isinstance(result.is_anomaly, bool)
    assert isinstance(result.attribution_scores, dict)
    assert len(result.attribution_scores) == 8, "attribution_scores deve ter 8 features"
    assert all(isinstance(v, float) for v in result.attribution_scores.values())
    assert isinstance(result.trimestres_usados, list)
    assert len(result.trimestres_usados) == 12, "trimestres_usados deve ter 12 elementos"


def test_anomaly_detector_rank_schema(trained_detector, synthetic_features_df):
    """Verifica que rank() retorna DataFrame com schema correto e ordenado."""
    import pandas as pd

    ranking = trained_detector.rank(synthetic_features_df)

    assert isinstance(ranking, pd.DataFrame)

    expected_cols = ["cd_cvm", "denom_cia", "score_anomalia", "rank", "is_anomaly", "feature_principal"]
    for col in expected_cols:
        assert col in ranking.columns, f"Coluna '{col}' ausente no ranking"

    # Verificar ordenação decrescente por score_anomalia
    scores = ranking["score_anomalia"].tolist()
    assert scores == sorted(scores, reverse=True), "ranking deve estar ordenado por score_anomalia decrescente"

    # Verificar que rank começa em 1 e é sequencial
    assert list(ranking["rank"]) == list(range(1, len(ranking) + 1))

    # Verificar tipos
    assert ranking["cd_cvm"].dtype in ("int64", "int32", object) or ranking["cd_cvm"].apply(lambda x: isinstance(x, int)).all()
    assert ranking["score_anomalia"].apply(lambda x: isinstance(x, float)).all()
    assert ranking["is_anomaly"].apply(lambda x: isinstance(x, bool)).all()


def test_anomaly_detector_score_raises_for_insufficient_quarters(trained_detector):
    """Verifica que score() lança ValueError para empresa com < 12 trimestres."""
    import pandas as pd
    import numpy as np

    # Criar DataFrame com apenas 5 trimestres para uma empresa fictícia
    rng = np.random.default_rng(99)
    rows = []
    for i in range(5):
        rows.append({
            "CD_CVM": 9999,
            "DENOM_CIA": "Empresa Teste",
            "DT_FIM_EXERC": f"2022-{(i+1)*2:02d}-28",
            "Trimestre_CVM": f"2022-Q{i+1}" if i < 4 else "2023-Q1",
            "Liquidez_Corrente": rng.uniform(0.5, 3.0),
            "Grau_Alavancagem": rng.uniform(0.1, 2.0),
            "Margem_Liquida": rng.uniform(-0.2, 0.3),
            "Variacao_FCO": rng.uniform(-0.5, 0.5),
            "Giro_Ativo": rng.uniform(0.1, 1.5),
            "AT_bruto": rng.uniform(1000, 10000),
            "PT_bruto": rng.uniform(500, 5000),
            "PL_bruto": rng.uniform(100, 3000),
        })

    df_insuficiente = pd.DataFrame(rows)

    with pytest.raises(ValueError, match="12"):
        trained_detector.score(cd_cvm=9999, features_df=df_insuficiente)
