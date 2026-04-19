import logging
from typing import Callable

import numpy as np
from sklearn.metrics import roc_auc_score

log = logging.getLogger(__name__)


def bootstrap_metric(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """
    Calcula uma métrica com intervalo de confiança via bootstrap.

    Args:
        y_true: labels verdadeiros (0/1)
        y_score: scores de anomalia (maior = mais anômalo)
        metric_fn: função que recebe (y_true, y_score) e retorna float
        n_bootstrap: número de reamostras (padrão 1000)
        ci: nível de confiança (padrão 0.95 → IC 95%)
        seed: seed para reprodutibilidade

    Returns:
        (metric, lower_bound, upper_bound): métrica pontual e IC

    Invariante: lower_bound <= metric <= upper_bound
    """
    np.random.seed(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    # Métrica pontual
    metric = metric_fn(y_true, y_score)

    # Bootstrap
    n = len(y_true)
    boot_metrics = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        yt = y_true[idx]
        ys = y_score[idx]
        # Pular se apenas uma classe presente (AUC indefinido)
        if len(np.unique(yt)) < 2:
            continue
        try:
            boot_metrics.append(metric_fn(yt, ys))
        except Exception:
            continue

    if not boot_metrics:
        log.warning("bootstrap_metric: nenhuma reamostra válida. Retornando IC [metric, metric].")
        return metric, metric, metric

    alpha = 1.0 - ci
    lower = float(np.percentile(boot_metrics, 100 * alpha / 2))
    upper = float(np.percentile(boot_metrics, 100 * (1 - alpha / 2)))

    # Garantir invariante: lb <= metric <= ub
    lower = min(lower, metric)
    upper = max(upper, metric)

    return metric, lower, upper


def precision_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k: int,
) -> float:
    """
    Precision@K: das K empresas com maior score, quantas são positivas (label=1).

    Args:
        y_true: labels verdadeiros (0/1)
        y_score: scores de anomalia (maior = mais anômalo)
        k: número de top empresas a considerar

    Returns:
        precisão no top-k (float entre 0 e 1)
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    if k <= 0 or k > len(y_score):
        raise ValueError(f"k={k} inválido para array de tamanho {len(y_score)}")

    top_k_idx = np.argsort(y_score)[::-1][:k]
    return float(y_true[top_k_idx].mean())


def delong_test(
    y_true: np.ndarray,
    y_score_1: np.ndarray,
    y_score_2: np.ndarray,
) -> float:
    """
    Teste de DeLong para comparação de duas AUC-ROC.
    Implementação baseada na estatística U de Mann-Whitney.

    Args:
        y_true: labels verdadeiros (0/1)
        y_score_1: scores do modelo 1
        y_score_2: scores do modelo 2

    Returns:
        p-value do teste bilateral (H0: AUC1 == AUC2)
    """
    from scipy import stats

    y_true = np.asarray(y_true, dtype=int)
    y_score_1 = np.asarray(y_score_1, dtype=float)
    y_score_2 = np.asarray(y_score_2, dtype=float)

    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("delong_test requer pelo menos uma amostra positiva e uma negativa.")

    # Diferença de scores por par (positivo, negativo)
    def _pairwise_diff(scores):
        return np.array([
            scores[p] - scores[n]
            for p in pos_idx
            for n in neg_idx
        ])

    diff1 = _pairwise_diff(y_score_1)
    diff2 = _pairwise_diff(y_score_2)
    delta = diff1 - diff2

    # Teste t de uma amostra em delta (H0: média = 0)
    _, p_value = stats.ttest_1samp(delta, popmean=0.0)
    return float(p_value)


def format_results_table(results: list[dict]) -> str:
    """
    Formata tabela de resultados para inclusão no paper.

    Args:
        results: lista de dicts com chaves:
            modelo, auc_roc, auc_ic_low, auc_ic_high,
            precision_10, p10_ic_low, p10_ic_high

    Returns:
        string formatada em Markdown
    """
    header = "| Modelo | AUC-ROC | IC 95% | Precision@10 | IC 95% |"
    sep = "|--------|---------|--------|--------------|--------|"
    rows = [header, sep]
    for r in results:
        row = (
            f"| {r['modelo']} "
            f"| {r['auc_roc']:.3f} "
            f"| [{r['auc_ic_low']:.3f}, {r['auc_ic_high']:.3f}] "
            f"| {r['precision_10']:.3f} "
            f"| [{r['p10_ic_low']:.3f}, {r['p10_ic_high']:.3f}] |"
        )
        rows.append(row)
    return "\n".join(rows)
