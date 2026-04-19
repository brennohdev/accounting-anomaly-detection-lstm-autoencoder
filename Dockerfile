# =============================================================================
# Dockerfile — anomaly-detection-cvm
#
# Multi-stage build com três targets:
#   base     → dependências comuns (Python + sistema)
#   train    → treinamento do modelo (inclui dev deps)
#   inference → serving/scoring (imagem mínima, sem dev deps)
#
# Uso:
#   docker build --target train     -t anomaly-cvm:train     .
#   docker build --target inference -t anomaly-cvm:inference .
# =============================================================================

# -----------------------------------------------------------------------------
# Stage 1: base — Python slim + dependências de sistema
# -----------------------------------------------------------------------------
FROM python:3.11-slim AS base

# Metadados
LABEL org.opencontainers.image.title="anomaly-detection-cvm" \
      org.opencontainers.image.description="Detecção de anomalias contábeis em companhias abertas brasileiras" \
      org.opencontainers.image.version="0.2.0"

# Variáveis de ambiente para Python em container
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Dependências de sistema mínimas
# - git: necessário para get_git_hash() em experiment.py
# - libgomp1: OpenMP, requerido pelo PyTorch CPU
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Usuário não-root (boa prática de segurança)
RUN groupadd --gid 1001 appgroup \
    && useradd --uid 1001 --gid appgroup --shell /bin/bash --create-home appuser

WORKDIR /app

# -----------------------------------------------------------------------------
# Stage 2: builder — instala dependências em camada separada
# Separar COPY pyproject.toml do COPY src/ maximiza cache:
# mudanças no código não reinvalidam a camada de dependências.
# -----------------------------------------------------------------------------
FROM base AS builder

# Copiar apenas o manifesto de dependências primeiro
COPY pyproject.toml .

# Instalar dependências de produção em /app/.venv isolado
# --no-deps no torch para evitar conflitos com versão CPU-only
RUN pip install --upgrade pip setuptools wheel \
    && pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install \
        pandas>=2.0 \
        pyarrow>=14.0 \
        scikit-learn>=1.3 \
        scipy>=1.11 \
        pymannkendall \
        pyyaml>=6.0 \
        click>=8.1

# Copiar código-fonte e instalar o pacote em modo não-editável
COPY src/ src/
COPY config.yaml .
RUN pip install --no-deps .

# -----------------------------------------------------------------------------
# Stage 3: train — imagem de treinamento
# Inclui dev deps (pytest, hypothesis) para permitir dry-run e testes no CI.
# -----------------------------------------------------------------------------
FROM builder AS train

# Dev dependencies para validação e testes
RUN pip install pytest pytest-cov hypothesis

# Copiar testes (útil para smoke test no CI antes de treinar)
COPY tests/ tests/

# Diretórios de dados montados via volume em runtime
# Não copiar data/ na imagem — dados ficam fora do container
RUN mkdir -p data/raw data/processed/models \
    && chown -R appuser:appgroup /app

USER appuser

# Healthcheck: valida que o CLI responde
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD anomaly-train --help > /dev/null || exit 1

ENTRYPOINT ["anomaly-train"]
CMD ["--help"]

# -----------------------------------------------------------------------------
# Stage 4: inference — imagem de scoring/ranking (mínima)
# Sem dev deps, sem testes. Apenas o necessário para servir o modelo.
# -----------------------------------------------------------------------------
FROM base AS inference

# Copiar apenas as dependências instaladas do builder (sem dev deps)
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin/anomaly-score /usr/local/bin/anomaly-score
COPY --from=builder /usr/local/bin/anomaly-rank  /usr/local/bin/anomaly-rank
COPY --from=builder /usr/local/bin/anomaly-runs  /usr/local/bin/anomaly-runs
COPY --from=builder /app/src  /app/src
COPY --from=builder /app/config.yaml /app/config.yaml

# Diretório para o modelo montado via volume
RUN mkdir -p /app/data/processed/models \
    && chown -R appuser:appgroup /app

USER appuser

WORKDIR /app

# Healthcheck: valida que o CLI de scoring responde
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD anomaly-score --help > /dev/null || exit 1

ENTRYPOINT ["anomaly-score"]
CMD ["--help"]
