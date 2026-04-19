from dataclasses import dataclass, field
import torch


@dataclass
class Window:
    """Janela temporal de seq_len trimestres para uma empresa.

    Representa uma sequência contígua de observações trimestrais de uma
    empresa, pronta para ser consumida pelo LSTM Autoencoder. O tensor
    já está normalizado (z-score por empresa via CompanyNormalizer).

    Attributes:
        cd_cvm: Código CVM único da empresa (identificador numérico CVM/B3).
        denom_cia: Nome da empresa conforme cadastro CVM.
        trimestres: Lista de períodos no formato Trimestre_CVM (ex.: ["2020-Q1",
            "2020-Q2", ..., "2022-Q4"]). Comprimento igual a seq_len.
        tensor: Tensor normalizado de shape (1, seq_len, n_features), onde
            seq_len=12 e n_features=8. Dimensão 0 é o batch size unitário
            para compatibilidade com o modelo.
        label: Rótulo binário para avaliação supervisionada. 0 indica empresa
            normal; 1 indica empresa com anomalia contábil conhecida.
    """

    cd_cvm: int
    denom_cia: str
    trimestres: list[str]
    tensor: torch.Tensor
    label: int


@dataclass
class AnomalyResult:
    """Resultado do scoring de anomalia para uma empresa.

    Produzido por ``AnomalyDetector.score()`` após passar a janela temporal
    pelo LSTM Autoencoder e calcular o erro de reconstrução e os gradient
    attribution scores por feature.

    Attributes:
        cd_cvm: Código CVM único da empresa.
        denom_cia: Nome da empresa conforme cadastro CVM.
        score_anomalia: Score contínuo de anomalia (erro de reconstrução MSE
            médio sobre a janela). Valores mais altos indicam maior desvio
            do padrão aprendido. Sempre não-negativo.
        is_anomaly: Classificação binária derivada de
            ``score_anomalia > threshold_theta``. True indica anomalia.
        attribution_scores: Dicionário mapeando nome da feature ao seu
            gradient attribution score. As chaves seguem a ordem definida
            em ``FEATURE_ORDER`` (Liquidez_Corrente, Grau_Alavancagem,
            Margem_Liquida, Variacao_FCO, Giro_Ativo, AT_norm, PT_norm,
            PL_norm). Valores representam a contribuição relativa de cada
            feature para o score de anomalia.
        trimestres_usados: Lista dos períodos Trimestre_CVM utilizados na
            janela de inferência, em ordem cronológica. Comprimento igual
            a seq_len (tipicamente 12).
    """

    cd_cvm: int
    denom_cia: str
    score_anomalia: float
    is_anomaly: bool
    attribution_scores: dict[str, float]
    trimestres_usados: list[str]


@dataclass
class RunMetadata:
    """Metadados de uma execução de treinamento.

    Registra todas as informações necessárias para reproduzir ou auditar
    um experimento de treinamento. Serializado como ``run_metadata.json``
    no diretório de artefatos da run.

    Attributes:
        run_id: Identificador único da run no formato
            ``run_YYYYMMDD_HHMMSS`` (ex.: "run_20240101_120000").
        timestamp_start: Timestamp ISO 8601 do início do treinamento
            (ex.: "2024-01-01T12:00:00").
        timestamp_end: Timestamp ISO 8601 do fim do treinamento
            (ex.: "2024-01-01T14:32:11").
        git_hash: Hash curto do commit Git ativo no momento do treinamento
            (ex.: "abc1234"). Permite rastrear a versão exata do código.
        config: Dicionário com todos os hiperparâmetros e caminhos usados,
            serializado a partir do objeto ``Config``.
        metrics: Dicionário com métricas finais do treinamento. Chaves
            esperadas: train_loss, val_loss, auc_roc, auc_ic_low,
            auc_ic_high, best_epoch, epochs_trained.
        artifacts: Dicionário mapeando nome lógico do artefato ao nome do
            arquivo relativo ao diretório da run (ex.:
            {"model": "model.pt", "normalization_params":
            "normalization_params.pkl"}).
        threshold_theta: Limiar de classificação binária calculado como
            percentil 95 do score de anomalia no conjunto de treino.
            Usado por ``AnomalyDetector`` para derivar ``is_anomaly``.
    """

    run_id: str
    timestamp_start: str
    timestamp_end: str
    git_hash: str
    config: dict
    metrics: dict
    artifacts: dict[str, str]
    threshold_theta: float
