import logging

import numpy as np
import pandas as pd
import torch
from torch import Tensor

log = logging.getLogger(__name__)

# Nomes das features na ordem do tensor (posições 0-7)
FEATURE_NAMES = [
    "Liquidez_Corrente",
    "Grau_Alavancagem",
    "Margem_Liquida",
    "Variacao_FCO",
    "Giro_Ativo",
    "AT_norm",
    "PT_norm",
    "PL_norm",
]


def compute_gradient_attribution(
    model: "LSTMAutoencoderV2",  # type: ignore
    x: Tensor,
) -> np.ndarray:
    """
    Calcula Attribution_Score por feature via gradientes do erro de reconstrução.

    Attribution_Score[f] = mean(|∂L/∂x_f|) sobre todos os timesteps.

    Args:
        model: LSTMAutoencoderV2 treinado
        x: Tensor de shape (1, seq_len, n_features) — uma única janela temporal

    Returns:
        attribution: np.ndarray de shape (n_features,) com atribuição por feature
    """
    model.eval()

    # Habilitar gradientes na entrada
    x_grad = x.clone().detach().requires_grad_(True)

    # Forward pass
    x_hat = model.forward(x_grad)

    # Loss: MSE de reconstrução
    loss = torch.nn.functional.mse_loss(x_hat, x_grad.detach())

    # Backward
    model.zero_grad()
    loss.backward()

    if x_grad.grad is None:
        log.warning("compute_gradient_attribution: gradiente é None. Retornando zeros.")
        return np.zeros(x.shape[2])

    # Attribution: mean(|∂L/∂x_f|) sobre batch e timesteps
    # x_grad.grad shape: (1, seq_len, n_features)
    attribution = x_grad.grad.abs().mean(dim=(0, 1)).detach().cpu().numpy()
    return attribution


def attribution_table(
    model: "LSTMAutoencoderV2",  # type: ignore
    windows: list[dict],
    top_k: int = 50,
    feature_names: list[str] = FEATURE_NAMES,
) -> pd.DataFrame:
    """
    Calcula Attribution_Score para as top-K empresas mais anômalas.

    Args:
        model: LSTMAutoencoderV2 treinado
        windows: lista de dicts com chaves:
            - "cd_cvm": int
            - "denom_cia": str
            - "trimestre": str (ex: "2023-Q1")
            - "tensor": Tensor de shape (1, seq_len, n_features)
        top_k: número de empresas a analisar
        feature_names: nomes das features na ordem do tensor

    Returns:
        DataFrame com colunas:
            CD_CVM, DENOM_CIA, Trimestre_CVM, Score_Anomalia,
            Feature_Principal, Attribution_Score_por_Feature
    """
    model.eval()

    # Calcular Score_Anomalia para todas as janelas
    scores = []
    for w in windows:
        x = w["tensor"]
        with torch.no_grad():
            err = model.reconstruction_error(x)
        scores.append({
            "cd_cvm": w["cd_cvm"],
            "denom_cia": w["denom_cia"],
            "trimestre": w.get("trimestre", ""),
            "score": err.item(),
            "tensor": x,
        })

    # Ordenar por score decrescente e pegar top-K
    scores.sort(key=lambda s: s["score"], reverse=True)
    top = scores[:top_k]

    # Calcular Attribution_Score para cada empresa no top-K
    rows = []
    for item in top:
        attr = compute_gradient_attribution(model, item["tensor"])
        feat_principal = feature_names[int(np.argmax(attr))]
        attr_dict = {f: float(v) for f, v in zip(feature_names, attr)}

        rows.append({
            "CD_CVM": item["cd_cvm"],
            "DENOM_CIA": item["denom_cia"],
            "Trimestre_CVM": item["trimestre"],
            "Score_Anomalia": item["score"],
            "Feature_Principal": feat_principal,
            "Attribution_Score_por_Feature": attr_dict,
        })

    return pd.DataFrame(rows)
