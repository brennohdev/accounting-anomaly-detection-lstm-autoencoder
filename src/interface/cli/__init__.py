"""Entry points da CLI do pacote anomaly-detection-CVM."""

from src.interface.cli.pipeline_cmd import anomaly_pipeline
from src.interface.cli.runs_cmd import anomaly_runs
from src.interface.cli.score_cmd import anomaly_rank, anomaly_score
from src.interface.cli.train_cmd import anomaly_train

__all__ = ["anomaly_pipeline", "anomaly_train", "anomaly_score", "anomaly_rank", "anomaly_runs"]
