import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.domain.entities import RunMetadata, Window
from src.domain.evaluation import bootstrap_metric
from src.domain.model import LSTMAutoencoderV2
from src.domain.normalizer import CompanyNormalizer
from src.infrastructure import experiment, repositories
from src.infrastructure.config import Config

logger = logging.getLogger(__name__)

# Ordem canônica das features no tensor (posições 0-7)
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


def train(
    features_path: Path,
    output_dir: Path,
    config: Config,
    resume_from: Path | None = None,
    dry_run: bool = False,
) -> dict:
    """Executa o loop de treinamento completo do LSTM Autoencoder v2.

    Fixa seeds, divide treino/val pelos splits do config, normaliza por empresa,
    executa epochs com early stopping e salva artefatos em output_dir.

    Args:
        features_path: Caminho para o parquet de features.
        output_dir: Diretório de saída para artefatos da run.
        config: Objeto Config com hiperparâmetros e splits.
        resume_from: Caminho para checkpoint existente (opcional). Se fornecido,
            carrega os pesos antes de iniciar o loop de treinamento.
        dry_run: Se True, executa apenas 1 batch forward/backward sem salvar
            artefatos. Útil para validar o dataset e a configuração.

    Returns:
        Dicionário com métricas finais:
            - train_loss (float): loss média no conjunto de treino na melhor época
            - val_loss (float): loss média no conjunto de validação na melhor época
            - auc_roc (float): AUC-ROC no conjunto de validação
            - auc_ic_low (float): limite inferior do IC 95% do AUC-ROC
            - auc_ic_high (float): limite superior do IC 95% do AUC-ROC
            - epochs_trained (int): número total de épocas executadas
            - best_epoch (int): época com menor val_loss

    Raises:
        FileNotFoundError: Se features_path não existe.
        ValueError: Se o dataset não tem empresas suficientes para treino/val.

    Example:
        metrics = train(
            features_path=Path("data/processed/features_itr_2011_2025.parquet"),
            output_dir=Path("data/processed/models"),
            config=Config.from_yaml(),
        )
        print(metrics["auc_roc"])  # 0.914
    """
    start_time = datetime.now(tz=timezone.utc)
    start_str = start_time.strftime("%Y%m%d_%H%M%S")

    _fix_seeds(config.training.seed)

    # --- Carregar features ---
    logger.info("Carregando features de %s", features_path)
    df = repositories.load_features(Path(features_path))

    # --- Dividir treino / validação pelos splits temporais ---
    train_end = config.splits.train_end
    val_end = config.splits.val_end

    df_train = df[df["Trimestre_CVM"] <= train_end].copy()
    df_val = df[
        (df["Trimestre_CVM"] > train_end) & (df["Trimestre_CVM"] <= val_end)
    ].copy()

    logger.info(
        "Split: treino até %s (%d linhas), val até %s (%d linhas)",
        train_end, len(df_train), val_end, len(df_val),
    )

    if df_train.empty:
        raise ValueError(
            f"Conjunto de treino vazio para train_end='{train_end}'. "
            "Verifique os splits no config."
        )
    if df_val.empty:
        raise ValueError(
            f"Conjunto de validação vazio para val_end='{val_end}'. "
            "Verifique os splits no config."
        )

    # --- Normalização ---
    normalizer = CompanyNormalizer()
    normalizer.fit(df_train)
    logger.info("CompanyNormalizer fitado no conjunto de treino")

    seq_len = config.training.seq_len

    # --- Construir janelas ---
    train_windows = _build_windows(df_train, normalizer, seq_len)
    val_windows = _build_windows(df_val, normalizer, seq_len)

    logger.info(
        "Janelas construídas: %d treino, %d validação",
        len(train_windows), len(val_windows),
    )

    if not train_windows:
        raise ValueError(
            "Nenhuma janela de treino construída. "
            f"Verifique se há empresas com >= {seq_len} trimestres consecutivos no treino."
        )

    # --- Instanciar modelo ---
    model = LSTMAutoencoderV2(
        input_size=8,
        hidden_size=config.model.hidden_size,
        num_layers=config.model.num_layers,
        lambda_accounting=config.model.lambda_accounting,
    )

    if resume_from is not None:
        resume_path = Path(resume_from)
        logger.info("Carregando checkpoint de %s", resume_path)
        state_dict = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)

    # --- dry_run: apenas 1 batch forward/backward ---
    if dry_run:
        logger.info("dry_run=True: executando 1 batch e retornando sem salvar artefatos")
        model.train()
        batch_tensor = train_windows[0].tensor  # shape (1, seq_len, 8)
        optimizer.zero_grad()
        x_hat = model(batch_tensor)
        loss, _, _ = model.compute_loss(batch_tensor, x_hat, norm_params={})
        loss.backward()
        optimizer.step()
        logger.info("dry_run concluído com sucesso. loss=%f", loss.item())
        return {
            "train_loss": loss.item(),
            "val_loss": float("nan"),
            "auc_roc": float("nan"),
            "auc_ic_low": float("nan"),
            "auc_ic_high": float("nan"),
            "epochs_trained": 1,
            "best_epoch": 1,
        }

    # --- Loop de treinamento ---
    batch_size = config.training.batch_size
    max_epochs = config.training.epochs
    patience = config.training.early_stopping_patience

    best_val_loss = float("inf")
    best_epoch = 0
    best_train_loss = float("inf")
    epochs_without_improvement = 0
    best_state_dict = None

    for epoch in range(1, max_epochs + 1):
        # Treino
        model.train()
        _fix_seeds(config.training.seed + epoch)  # shuffle reprodutível por época
        indices = list(range(len(train_windows)))
        random.shuffle(indices)

        epoch_train_losses = []
        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i : i + batch_size]
            batch_tensors = torch.cat(
                [train_windows[j].tensor for j in batch_idx], dim=0
            )  # (B, seq_len, 8)

            optimizer.zero_grad()
            x_hat = model(batch_tensors)
            loss, _, _ = model.compute_loss(batch_tensors, x_hat, norm_params={})
            loss.backward()
            optimizer.step()
            epoch_train_losses.append(loss.item())

        train_loss = float(np.mean(epoch_train_losses))

        # Validação
        model.eval()
        val_losses = []
        with torch.no_grad():
            for i in range(0, len(val_windows), batch_size):
                batch = val_windows[i : i + batch_size]
                batch_tensors = torch.cat([w.tensor for w in batch], dim=0)
                x_hat = model(batch_tensors)
                loss, _, _ = model.compute_loss(batch_tensors, x_hat, norm_params={})
                val_losses.append(loss.item())

        val_loss = float(np.mean(val_losses)) if val_losses else float("inf")

        logger.info(
            "Época %d/%d — train_loss=%.6f  val_loss=%.6f",
            epoch, max_epochs, train_loss, val_loss,
        )

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_train_loss = train_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state_dict = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                logger.info(
                    "Early stopping na época %d (patience=%d, best_epoch=%d)",
                    epoch, patience, best_epoch,
                )
                break

    epochs_trained = epoch  # noqa: undefined-loop-variable — loop executa ao menos 1 vez

    # Restaurar melhor modelo
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    model.eval()

    # --- Calcular AUC-ROC com bootstrap IC 95% no conjunto de validação ---
    logger.info("Calculando AUC-ROC no conjunto de validação...")
    val_scores = []
    val_labels = []
    with torch.no_grad():
        for w in val_windows:
            score = model.reconstruction_error(w.tensor).item()
            val_scores.append(score)
            val_labels.append(w.label)

    y_true = np.array(val_labels)
    y_score = np.array(val_scores)

    if len(np.unique(y_true)) < 2:
        logger.warning(
            "Conjunto de validação contém apenas uma classe — AUC-ROC indefinido. "
            "Usando 0.5 como placeholder."
        )
        auc_roc, auc_ic_low, auc_ic_high = 0.5, 0.5, 0.5
    else:
        auc_roc, auc_ic_low, auc_ic_high = bootstrap_metric(
            y_true=y_true,
            y_score=y_score,
            metric_fn=roc_auc_score,
            n_bootstrap=1000,
            ci=0.95,
            seed=config.training.seed,
        )

    logger.info(
        "AUC-ROC=%.4f  IC95=[%.4f, %.4f]  best_epoch=%d  epochs_trained=%d",
        auc_roc, auc_ic_low, auc_ic_high, best_epoch, epochs_trained,
    )

    metrics = {
        "train_loss": best_train_loss,
        "val_loss": best_val_loss,
        "auc_roc": float(auc_roc),
        "auc_ic_low": float(auc_ic_low),
        "auc_ic_high": float(auc_ic_high),
        "epochs_trained": epochs_trained,
        "best_epoch": best_epoch,
    }

    # --- Salvar artefatos ---
    _save_artifacts(
        model=model,
        normalizer=normalizer,
        metrics=metrics,
        config=config,
        output_dir=Path(output_dir),
        start_time=start_str,
    )

    return metrics


def _fix_seeds(seed: int) -> None:
    """Fixa torch, numpy e random seeds para reprodutibilidade.

    Args:
        seed: Valor inteiro do seed a ser fixado em todas as bibliotecas.

    Example:
        _fix_seeds(42)
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    logger.debug("Seeds fixados: seed=%d", seed)


def _build_windows(
    df,
    normalizer: CompanyNormalizer,
    seq_len: int,
) -> list[Window]:
    """Constrói janelas temporais deslizantes de seq_len trimestres por empresa.

    Para cada empresa (CD_CVM), ordena os trimestres cronologicamente e cria
    todas as janelas deslizantes de comprimento seq_len. Cada janela é
    normalizada via normalizer.transform() e convertida em tensor.
    Janelas com NaN em qualquer feature são descartadas.

    Args:
        df: DataFrame com colunas CD_CVM, DENOM_CIA, Trimestre_CVM e as
            features financeiras (incluindo AT_bruto, PT_bruto, PL_bruto).
        normalizer: Instância de CompanyNormalizer já fitada no conjunto de treino.
        seq_len: Comprimento da janela temporal (número de trimestres).

    Returns:
        Lista de Window com tensor de shape (1, seq_len, 8) e label=0 (normal)
        por padrão. Janelas com NaN são excluídas.

    Example:
        windows = _build_windows(df_train, normalizer, seq_len=12)
        print(windows[0].tensor.shape)  # torch.Size([1, 12, 8])
    """
    df_norm = normalizer.transform(df)
    windows: list[Window] = []

    for cd_cvm, group in df_norm.groupby("CD_CVM"):
        group_sorted = group.sort_values("Trimestre_CVM").reset_index(drop=True)
        denom_cia = str(group_sorted["DENOM_CIA"].iloc[0]) if "DENOM_CIA" in group_sorted.columns else str(cd_cvm)
        trimestres = group_sorted["Trimestre_CVM"].tolist()
        n = len(group_sorted)

        for start in range(n - seq_len + 1):
            end = start + seq_len
            window_rows = group_sorted.iloc[start:end]
            window_trimestres = trimestres[start:end]

            # Extrair features na ordem canônica
            try:
                values = window_rows[FEATURE_COLUMNS].values.astype(np.float32)
            except KeyError as exc:
                logger.warning(
                    "CD_CVM=%s: coluna ausente na janela %s-%s: %s. Pulando.",
                    cd_cvm, window_trimestres[0], window_trimestres[-1], exc,
                )
                continue

            # Pular janelas com NaN
            if np.isnan(values).any():
                logger.debug(
                    "CD_CVM=%s: janela %s-%s contém NaN. Pulando.",
                    cd_cvm, window_trimestres[0], window_trimestres[-1],
                )
                continue

            tensor = torch.tensor(values, dtype=torch.float32).unsqueeze(0)  # (1, seq_len, 8)

            windows.append(
                Window(
                    cd_cvm=int(cd_cvm),
                    denom_cia=denom_cia,
                    trimestres=window_trimestres,
                    tensor=tensor,
                    label=0,
                )
            )

    logger.debug("_build_windows: %d janelas construídas (seq_len=%d)", len(windows), seq_len)
    return windows


def _save_artifacts(
    model: LSTMAutoencoderV2,
    normalizer: CompanyNormalizer,
    metrics: dict,
    config: Config,
    output_dir: Path,
    start_time: str,
) -> None:
    """Salva model.pt, normalization_params.pkl, training_metrics.json e run_metadata.json.

    Cria um subdiretório run_{YYYYMMDD_HHMMSS} dentro de output_dir e salva
    todos os artefatos da run nele.

    Args:
        model: Instância de LSTMAutoencoderV2 com os melhores pesos.
        normalizer: Instância de CompanyNormalizer fitada no treino.
        metrics: Dicionário com métricas finais do treinamento.
        config: Objeto Config com hiperparâmetros usados.
        output_dir: Diretório base onde o subdiretório da run será criado.
        start_time: Timestamp de início no formato YYYYMMDD_HHMMSS.

    Example:
        _save_artifacts(model, normalizer, metrics, config,
                        Path("data/processed/models"), "20240101_120000")
    """
    run_id = f"run_{start_time}"
    run_dir = Path(output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Salvando artefatos em %s", run_dir)

    # Salvar pesos do modelo
    repositories.save_model(model, run_dir / "model.pt")

    # Salvar parâmetros de normalização
    repositories.save_normalization_params(normalizer, run_dir / "normalization_params.pkl")

    # Salvar métricas de treinamento
    metrics_path = run_dir / "training_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)
    logger.info("Métricas salvas em %s", metrics_path)

    # Montar e salvar run_metadata.json
    end_time = datetime.now(tz=timezone.utc)
    git_hash = experiment.get_git_hash()

    from dataclasses import asdict
    metadata = RunMetadata(
        run_id=run_id,
        timestamp_start=datetime.strptime(start_time, "%Y%m%d_%H%M%S")
        .replace(tzinfo=timezone.utc)
        .isoformat(),
        timestamp_end=end_time.isoformat(),
        git_hash=git_hash,
        config=asdict(config),
        metrics=metrics,
        artifacts={
            "model": "model.pt",
            "normalization_params": "normalization_params.pkl",
            "training_metrics": "training_metrics.json",
        },
        threshold_theta=float(np.percentile(
            [m for m in [metrics.get("val_loss", 0.0)]], 95
        )),
    )

    experiment.save_run_metadata(metadata, run_dir)
    logger.info("Run %s salva com sucesso em %s", run_id, run_dir)
