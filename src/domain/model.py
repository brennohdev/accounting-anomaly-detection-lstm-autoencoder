import torch
import torch.nn as nn
from torch import Tensor

# Índices das features brutas no tensor de entrada
IDX_AT = 5
IDX_PT = 6
IDX_PL = 7
N_FEATURES = 8


class LSTMAutoencoderV2(nn.Module):
    """
    LSTM Autoencoder com custom loss contábil (A = P + PL).

    Args:
        input_size: número de features (padrão 8)
        hidden_size: dimensão do estado oculto do LSTM (padrão 64)
        num_layers: número de camadas LSTM (padrão 2)
        lambda_accounting: peso da penalidade contábil na loss (padrão 0.1)
    """

    def __init__(
        self,
        input_size: int = N_FEATURES,
        hidden_size: int = 64,
        num_layers: int = 2,
        lambda_accounting: float = 0.1,
    ):
        super().__init__()

        if lambda_accounting < 0:
            raise ValueError(
                f"lambda_accounting deve ser >= 0, recebido: {lambda_accounting}"
            )

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lambda_accounting = lambda_accounting

        # Encoder
        self.encoder_lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )

        # Decoder
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        self.output_layer = nn.Linear(hidden_size, input_size)

    def encode(self, x: Tensor) -> Tensor:
        """
        Codifica a sequência de entrada no vetor latente.

        Args:
            x: Tensor de shape (batch, seq_len, input_size)

        Returns:
            h: Tensor de shape (batch, hidden_size) — último hidden state
        """
        _, (h_n, _) = self.encoder_lstm(x)
        # h_n shape: (num_layers, batch, hidden_size) — pegar última camada
        return h_n[-1]  # (batch, hidden_size)

    def decode(self, h: Tensor, seq_len: int) -> Tensor:
        """
        Decodifica o vetor latente de volta para a sequência.

        Args:
            h: Tensor de shape (batch, hidden_size)
            seq_len: comprimento da sequência a reconstruir

        Returns:
            x_hat: Tensor de shape (batch, seq_len, input_size)
        """
        # RepeatVector: expande h para (batch, seq_len, hidden_size)
        h_repeated = h.unsqueeze(1).repeat(1, seq_len, 1)
        decoder_out, _ = self.decoder_lstm(h_repeated)
        x_hat = self.output_layer(decoder_out)
        return x_hat

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass completo: x → encode → decode → x_hat.

        Args:
            x: Tensor de shape (batch, seq_len, input_size)

        Returns:
            x_hat: Tensor de shape (batch, seq_len, input_size)

        Raises:
            ValueError: se shape[2] != input_size ou se x contiver NaN
        """
        if x.dim() != 3 or x.shape[2] != self.input_size:
            raise ValueError(
                f"Shape esperado: (batch, seq_len, {self.input_size}), "
                f"recebido: {tuple(x.shape)}"
            )
        if torch.isnan(x).any():
            raise ValueError("Tensor de entrada contém NaN. Verifique o pré-processamento.")

        h = self.encode(x)
        x_hat = self.decode(h, seq_len=x.shape[1])
        return x_hat

    def compute_loss(
        self,
        x: Tensor,
        x_hat: Tensor,
        norm_params: dict,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Calcula a custom loss: L_total = L_MSE + λ * L_accounting.

        A penalidade contábil é calculada com AT/PT/PL desnormalizados para
        a escala original (reais), não com os valores normalizados.

        Args:
            x: entrada original (batch, seq_len, 8)
            x_hat: reconstrução do modelo (batch, seq_len, 8)
            norm_params: dict com parâmetros de normalização por empresa.
                Formato: {cd_cvm: {"AT_bruto": {"mu": float, "sigma": float}, ...}}
                Pode ser None ou {} para usar λ=0 efetivamente (sem desnormalização).

        Returns:
            (L_total, L_mse, L_accounting): tupla de tensores escalares
        """
        # L_MSE: erro de reconstrução médio
        l_mse = nn.functional.mse_loss(x_hat, x)

        if self.lambda_accounting == 0.0 or not norm_params:
            zero = torch.tensor(0.0, device=x.device, dtype=x.dtype)
            return l_mse, l_mse, zero

        # Desnormalizar AT, PT, PL reconstruídos
        # norm_params pode ser um dict agregado (médias do batch) para simplificar
        # Aqui usamos os parâmetros médios do batch como aproximação eficiente
        at_hat_norm = x_hat[:, :, IDX_AT]  # (batch, seq_len)
        pt_hat_norm = x_hat[:, :, IDX_PT]
        pl_hat_norm = x_hat[:, :, IDX_PL]

        # Extrair mu e sigma médios do batch (escalar por feature)
        mu_at = norm_params.get("AT_bruto", {}).get("mu", 0.0)
        sigma_at = norm_params.get("AT_bruto", {}).get("sigma", 1.0)
        mu_pt = norm_params.get("PT_bruto", {}).get("mu", 0.0)
        sigma_pt = norm_params.get("PT_bruto", {}).get("sigma", 1.0)
        mu_pl = norm_params.get("PL_bruto", {}).get("mu", 0.0)
        sigma_pl = norm_params.get("PL_bruto", {}).get("sigma", 1.0)

        # Desnormalizar: x_real = x_norm * sigma + mu
        at_hat_real = at_hat_norm * sigma_at + mu_at
        pt_hat_real = pt_hat_norm * sigma_pt + mu_pt
        pl_hat_real = pl_hat_norm * sigma_pl + mu_pl

        # Penalidade: mean(|AT_hat - (PT_hat + PL_hat)| / |AT_hat|)
        # Normalizada pelo AT para ser adimensional (mesma escala do MSE)
        at_abs = torch.abs(at_hat_real).clamp(min=1.0)  # evitar divisão por zero
        l_accounting = torch.mean(
            torch.abs(at_hat_real - (pt_hat_real + pl_hat_real)) / at_abs
        )

        l_total = l_mse + self.lambda_accounting * l_accounting

        return l_total, l_mse, l_accounting

    def reconstruction_error(self, x: Tensor) -> Tensor:
        """
        Calcula o erro de reconstrução por amostra (Score_Anomalia).

        Args:
            x: Tensor de shape (batch, seq_len, input_size)

        Returns:
            errors: Tensor de shape (batch,) com MSE por amostra
        """
        with torch.no_grad():
            x_hat = self.forward(x)
            errors = ((x - x_hat) ** 2).mean(dim=(1, 2))
        return errors
