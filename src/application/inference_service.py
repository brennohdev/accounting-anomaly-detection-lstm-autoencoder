import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.domain.attribution import FEATURE_NAMES, compute_gradient_attribution
from src.domain.entities import AnomalyResult
from src.infrastructure.repositories import load_model, load_normalization_params

logger = logging.getLogger(__name__)

# Ordem canônica das features no tensor (posições 0-7) — idêntica ao train_service
FEATURE_COLUMNS = [
    "Liquidez_Corrente",
    "Grau_Alavancagem",
    "Margem_Liquida",
    "Variacao_FCO",
    "Giro_Ativo",
    "AT_norm",
    "PT_norm",
    "PL_norm",
]

SEQ_LEN = 12


class AnomalyDetector:
    """Motor de scoring de anomalias contábeis para produção.

    Carrega modelo treinado e parâmetros de normalização uma única vez
    no construtor. Todas as chamadas a score() são stateless.

    Args:
        model_path: Caminho para o arquivo ``model.pt`` com os pesos do modelo.
        norm_params_path: Caminho para o arquivo ``normalization_params.pkl``
            com os parâmetros de normalização.
        threshold_theta: Limiar para classificação binária ``is_anomaly``.
            Se ``None``, tenta carregar de ``run_metadata.json`` no mesmo
            diretório que ``model_path``. Se não encontrado, usa ``0.0``
            (todos os scores > 0 são anomalias).
        device: Dispositivo de inferência. ``"auto"`` seleciona ``"cuda"``
            se disponível, caso contrário ``"cpu"``.

    Example:
        detector = AnomalyDetector(
            model_path=Path("data/processed/models/run_20240101_120000/model.pt"),
            norm_params_path=Path(
                "data/processed/models/run_20240101_120000/normalization_params.pkl"
            ),
        )
        result = detector.score(cd_cvm=19348, features_df=df)
        print(result.score_anomalia)   # 0.0342
        print(result.is_anomaly)       # True
    """

    def __init__(
        self,
        model_path: Path,
        norm_params_path: Path,
        threshold_theta: float | None = None,
        device: str = "auto",
    ) -> None:
        """Inicializa o AnomalyDetector carregando modelo e normalizador.

        Args:
            model_path: Caminho para ``model.pt``.
            norm_params_path: Caminho para ``normalization_params.pkl``.
            threshold_theta: Limiar de classificação binária. Se ``None``,
                tenta carregar de ``run_metadata.json`` no mesmo diretório
                que ``model_path``. Fallback para ``0.0``.
            device: ``"auto"``, ``"cpu"`` ou ``"cuda"``.
        """
        model_path = Path(model_path)
        norm_params_path = Path(norm_params_path)

        # Resolver device
        if device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = device
        logger.info("AnomalyDetector usando device=%s", self._device)

        # Carregar modelo
        logger.info("Carregando modelo de %s", model_path)
        self._model = load_model(model_path)
        self._model.to(self._device)
        self._model.eval()

        # Carregar normalizador
        logger.info("Carregando parâmetros de normalização de %s", norm_params_path)
        self._normalizer = load_normalization_params(norm_params_path)

        # Resolver threshold_theta
        if threshold_theta is not None:
            self._threshold_theta = float(threshold_theta)
            logger.info("threshold_theta fornecido: %.6f", self._threshold_theta)
        else:
            self._threshold_theta = self._load_threshold_from_metadata(model_path)

    def _load_threshold_from_metadata(self, model_path: Path) -> float:
        """Tenta carregar threshold_theta de run_metadata.json no mesmo diretório.

        Args:
            model_path: Caminho para ``model.pt`` — o diretório pai é
                inspecionado em busca de ``run_metadata.json``.

        Returns:
            Valor de ``threshold_theta`` do metadata, ou ``0.0`` como fallback.
        """
        metadata_path = model_path.parent / "run_metadata.json"
        if metadata_path.exists():
            try:
                with metadata_path.open("r", encoding="utf-8") as fh:
                    data = json.load(fh)
                theta = float(data.get("threshold_theta", 0.0))
                logger.info(
                    "threshold_theta carregado de run_metadata.json: %.6f", theta
                )
                return theta
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Falha ao carregar threshold_theta de %s: %s. Usando 0.0.",
                    metadata_path,
                    exc,
                )
        else:
            logger.warning(
                "run_metadata.json não encontrado em %s. Usando threshold_theta=0.0.",
                model_path.parent,
            )
        return 0.0

    def score(self, cd_cvm: int, features_df: pd.DataFrame) -> AnomalyResult:
        """Calcula Score_Anomalia e Attribution_Score para uma empresa.

        Filtra ``features_df`` pelo ``cd_cvm``, ordena por ``Trimestre_CVM``,
        pega os últimos ``seq_len=12`` trimestres consecutivos, normaliza,
        constrói o tensor de entrada e calcula o erro de reconstrução.

        Args:
            cd_cvm: Código CVM da empresa a ser avaliada.
            features_df: DataFrame com colunas ``CD_CVM``, ``DENOM_CIA``,
                ``Trimestre_CVM`` e as 8 features financeiras (incluindo
                ``AT_bruto``, ``PT_bruto``, ``PL_bruto`` para normalização).

        Returns:
            ``AnomalyResult`` com ``score_anomalia``, ``is_anomaly``,
            ``attribution_scores`` e ``trimestres_usados``.

        Raises:
            KeyError: Se ``cd_cvm`` não é encontrado em ``features_df``.
            ValueError: Se a empresa tem menos de 12 trimestres disponíveis,
                ou se o tensor resultante contém NaN.

        Example:
            result = detector.score(19348, df)
            print(result.score_anomalia)   # 0.0342
            print(result.is_anomaly)       # True
        """
        # Filtrar pelo cd_cvm
        empresa_df = features_df[features_df["CD_CVM"] == cd_cvm]
        if empresa_df.empty:
            raise KeyError(
                f"CD_CVM={cd_cvm} não encontrado em features_df. "
                "Verifique se o código CVM está correto."
            )

        # Nome da empresa
        denom_cia = (
            str(empresa_df["DENOM_CIA"].iloc[0])
            if "DENOM_CIA" in empresa_df.columns
            else str(cd_cvm)
        )

        # Ordenar por Trimestre_CVM e pegar os últimos SEQ_LEN trimestres
        empresa_sorted = empresa_df.sort_values("Trimestre_CVM").reset_index(drop=True)
        n_trimestres = len(empresa_sorted)

        if n_trimestres < SEQ_LEN:
            raise ValueError(
                f"Empresa CD_CVM={cd_cvm} ({denom_cia}) tem apenas "
                f"{n_trimestres} trimestre(s) disponível(is), "
                f"mas o mínimo necessário é {SEQ_LEN}."
            )

        janela = empresa_sorted.iloc[-SEQ_LEN:].copy()
        trimestres_usados = janela["Trimestre_CVM"].tolist()

        # Normalizar via normalizer.transform()
        # O normalizer espera coluna CD_CVM (não cd_cvm minúsculo)
        janela_norm = self._normalizer.transform(janela)

        # Construir tensor (1, SEQ_LEN, 8) com as 8 features na ordem canônica
        try:
            values = janela_norm[FEATURE_COLUMNS].values.astype(np.float32)
        except KeyError as exc:
            raise KeyError(
                f"Coluna ausente no DataFrame normalizado para CD_CVM={cd_cvm}: {exc}. "
                f"Colunas esperadas: {FEATURE_COLUMNS}"
            ) from exc

        # Verificar NaN
        if np.isnan(values).any():
            nan_cols = [
                col
                for col, has_nan in zip(
                    FEATURE_COLUMNS, np.isnan(values).any(axis=0)
                )
                if has_nan
            ]
            raise ValueError(
                f"Tensor para CD_CVM={cd_cvm} contém NaN nas features: {nan_cols}. "
                "Verifique o pré-processamento dos dados."
            )

        tensor = torch.tensor(values, dtype=torch.float32).unsqueeze(0)  # (1, 12, 8)
        tensor = tensor.to(self._device)

        # Calcular reconstruction_error
        reconstruction_error = self._model.reconstruction_error(tensor)
        score_anomalia = float(reconstruction_error.item())

        # Calcular attribution_scores via compute_gradient_attribution
        attribution = compute_gradient_attribution(self._model, tensor)
        attribution_scores = {
            feat: float(val) for feat, val in zip(FEATURE_NAMES, attribution)
        }

        is_anomaly = score_anomalia > self._threshold_theta

        logger.debug(
            "score CD_CVM=%d: score=%.6f, is_anomaly=%s, threshold=%.6f",
            cd_cvm,
            score_anomalia,
            is_anomaly,
            self._threshold_theta,
        )

        return AnomalyResult(
            cd_cvm=cd_cvm,
            denom_cia=denom_cia,
            score_anomalia=score_anomalia,
            is_anomaly=is_anomaly,
            attribution_scores=attribution_scores,
            trimestres_usados=trimestres_usados,
        )

    def rank(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Calcula Score_Anomalia para todas as empresas elegíveis no DataFrame.

        Itera sobre todos os ``CD_CVM`` únicos em ``features_df``, chama
        ``score()`` para cada empresa com >= 12 trimestres disponíveis e
        pula silenciosamente as demais.

        Args:
            features_df: DataFrame com colunas ``CD_CVM``, ``DENOM_CIA``,
                ``Trimestre_CVM`` e as 8 features financeiras.

        Returns:
            DataFrame com colunas ``cd_cvm``, ``denom_cia``,
            ``score_anomalia``, ``rank``, ``is_anomaly``,
            ``feature_principal``. Ordenado por ``score_anomalia``
            decrescente. ``rank`` começa em 1.

        Example:
            ranking = detector.rank(df)
            print(ranking.head(10))
        """
        cd_cvms = features_df["CD_CVM"].unique()
        logger.info("rank: avaliando %d empresas únicas", len(cd_cvms))

        rows = []
        skipped = 0

        for cd_cvm in cd_cvms:
            try:
                result = self.score(int(cd_cvm), features_df)
                # Feature principal: a de maior attribution score
                feature_principal = max(
                    result.attribution_scores, key=result.attribution_scores.get
                )
                rows.append(
                    {
                        "cd_cvm": result.cd_cvm,
                        "denom_cia": result.denom_cia,
                        "score_anomalia": result.score_anomalia,
                        "is_anomaly": result.is_anomaly,
                        "feature_principal": feature_principal,
                    }
                )
            except ValueError:
                # Empresa com < 12 trimestres — pular silenciosamente
                skipped += 1
                logger.debug("CD_CVM=%d pulado: trimestres insuficientes", cd_cvm)

        logger.info(
            "rank: %d empresas avaliadas, %d puladas por trimestres insuficientes",
            len(rows),
            skipped,
        )

        if not rows:
            return pd.DataFrame(
                columns=[
                    "cd_cvm",
                    "denom_cia",
                    "score_anomalia",
                    "rank",
                    "is_anomaly",
                    "feature_principal",
                ]
            )

        df_result = pd.DataFrame(rows)
        df_result = df_result.sort_values("score_anomalia", ascending=False).reset_index(
            drop=True
        )
        df_result.insert(3, "rank", range(1, len(df_result) + 1))

        return df_result
