import pytest
import torch

from src.domain.model import LSTMAutoencoderV2, N_FEATURES


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_model(lambda_accounting: float = 0.1, hidden_size: int = 16, num_layers: int = 1) -> LSTMAutoencoderV2:
    """Cria modelo leve para testes (hidden_size pequeno para ser rápido)."""
    return LSTMAutoencoderV2(
        input_size=N_FEATURES,
        hidden_size=hidden_size,
        num_layers=num_layers,
        lambda_accounting=lambda_accounting,
    )


def _make_batch(batch: int = 2, seq_len: int = 12, n_features: int = N_FEATURES) -> torch.Tensor:
    """Cria tensor sintético sem NaN."""
    torch.manual_seed(0)
    return torch.randn(batch, seq_len, n_features)


# ---------------------------------------------------------------------------
# Testes
# ---------------------------------------------------------------------------


def test_custom_loss_lambda_zero_equals_mse():
    # Property: com lambda_accounting=0, L_total deve ser igual a L_mse
    model = _make_model(lambda_accounting=0.0)
    x = _make_batch()
    with torch.no_grad():
        x_hat = model(x)
    l_total, l_mse, l_accounting = model.compute_loss(x, x_hat, norm_params={})

    assert torch.isclose(l_total, l_mse, atol=1e-7), (
        f"Com lambda=0, L_total ({l_total.item():.8f}) deve ser igual a L_mse ({l_mse.item():.8f})"
    )
    assert l_accounting.item() == 0.0, "L_accounting deve ser 0 quando lambda=0"


def test_forward_shape():
    # Verifica que forward retorna tensor de mesmo shape que a entrada
    model = _make_model()
    x = _make_batch(batch=3, seq_len=8)
    with torch.no_grad():
        x_hat = model(x)
    assert x_hat.shape == x.shape, (
        f"Shape da saída {x_hat.shape} deve ser igual ao shape da entrada {x.shape}"
    )


def test_forward_raises_on_nan():
    # Verifica que forward lança ValueError para tensor com NaN
    model = _make_model()
    x = _make_batch()
    x[0, 0, 0] = float("nan")  # introduzir NaN

    with pytest.raises(ValueError, match="NaN"):
        model(x)


def test_reconstruction_error_nonnegative():
    # Verifica que reconstruction_error retorna valores >= 0 para qualquer entrada válida
    model = _make_model()
    x = _make_batch(batch=4, seq_len=12)
    errors = model.reconstruction_error(x)

    assert errors.shape == (4,), f"Shape esperado (4,), recebido {errors.shape}"
    assert (errors >= 0).all(), (
        f"reconstruction_error deve ser >= 0, mas encontrou valores negativos: {errors}"
    )


def test_forward_raises_on_wrong_shape():
    # Verifica que forward lança ValueError para shape incorreto (n_features errado)
    model = _make_model()
    x_wrong = torch.randn(2, 12, N_FEATURES + 1)  # feature a mais

    with pytest.raises(ValueError, match="Shape esperado"):
        model(x_wrong)
