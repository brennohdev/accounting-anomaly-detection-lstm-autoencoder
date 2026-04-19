"""
Camada de domínio — regras de negócio sem dependências externas ao pacote.
"""

from src.domain.entities import Window, AnomalyResult, RunMetadata
from src.domain.model import LSTMAutoencoderV2
from src.domain.normalizer import CompanyNormalizer, SectorNormalizer
from src.domain.attribution import compute_gradient_attribution, attribution_table, FEATURE_NAMES
from src.domain.evaluation import bootstrap_metric, precision_at_k, delong_test
from src.domain.pipeline_itr import rodar_pipeline_itr, filtrar_e_deduplicar

__all__ = [
    "Window",
    "AnomalyResult",
    "RunMetadata",
    "LSTMAutoencoderV2",
    "CompanyNormalizer",
    "SectorNormalizer",
    "compute_gradient_attribution",
    "attribution_table",
    "FEATURE_NAMES",
    "bootstrap_metric",
    "precision_at_k",
    "delong_test",
    "rodar_pipeline_itr",
    "filtrar_e_deduplicar",
]
