# Guia de Contribuição

## Configurar o ambiente de desenvolvimento

```bash
# Clonar o repositório e instalar em modo editável com dependências de dev
pip install -e ".[dev]"
```

Isso instala o pacote e todas as dependências necessárias para testes (`pytest`, `pytest-cov`, `hypothesis`).

---

## Executar os testes

```bash
# Todos os testes
pytest tests/ -v

# Com cobertura
pytest tests/ -v --cov=src --cov-report=term-missing

# Apenas testes de um módulo específico
pytest tests/domain/ -v
pytest tests/application/ -v
pytest tests/infrastructure/ -v
```

---

## Como adicionar um novo modelo

1. Crie o arquivo do modelo em `src/domain/`, por exemplo `src/domain/model_v3.py`.
   - Implemente a arquitetura como subclasse de `torch.nn.Module`.
   - Documente a assinatura de `forward()` com os shapes esperados.

2. Atualize `src/application/train_service.py`:
   - Adicione o novo modelo como opção no parâmetro `model_type` da função `train()`.
   - Garanta que os artefatos salvos (`model.pt`) sejam compatíveis com `AnomalyDetector`.

3. Atualize `src/application/inference_service.py` se o novo modelo tiver interface diferente de `LSTMAutoencoderV2`.

4. Adicione testes unitários em `tests/domain/test_model_v3.py` cobrindo:
   - Shape do output (`(batch, seq_len, n_features)`)
   - Custom loss com λ=0 equivale a MSE puro
   - Ausência de NaN no output para entrada válida

---

## Como adicionar uma nova feature financeira

1. Atualize `src/domain/pipeline_itr.py`:
   - Adicione o cálculo da nova feature na função de feature engineering.
   - Documente a fórmula e as contas CVM utilizadas.

2. Atualize `FEATURE_COLUMNS` em `src/application/train_service.py` e `src/application/inference_service.py` para incluir a nova feature.

3. Atualize o schema esperado em `tests/conftest.py` (fixture `synthetic_features_df`) para incluir a nova coluna.

4. Atualize a tabela de features no `README.md`.

5. Execute os testes para garantir que nada quebrou:
   ```bash
   pytest tests/ -v
   ```

> **Atenção:** Adicionar features altera o shape do tensor de entrada do modelo (`n_features`). Modelos treinados com a configuração anterior serão incompatíveis com a nova feature. Será necessário re-treinar.

---

## Convenções de código

- Todos os módulos em `src/` usam `logging.getLogger(__name__)` — sem `print()` em código de produção.
- Docstrings no formato Google Style com descrição, parâmetros, retorno e exemplo de uso.
- Dependências sempre apontam para dentro: `interface` → `application` → `domain`. A camada `infrastructure` implementa interfaces do `domain` e é injetada nas camadas externas.
- Nenhum notebook em `notebooks/` deve ser modificado — toda lógica reutilizável pertence a `src/`.

---

## Docker

O projeto tem dois targets de imagem com propósitos distintos.

### Builds

```bash
# Imagem de treinamento (inclui pytest, hypothesis)
docker build --target train -t anomaly-cvm:train .

# Imagem de inferência (mínima, apenas scoring)
docker build --target inference -t anomaly-cvm:inference .
```

### Treinamento

```bash
# Ingerir dados ITR
docker compose run --rm pipeline ingest --anos-inicio 2011 --anos-fim 2025

# Treinar o modelo (dados montados via volume em ./data)
docker compose run --rm train \
  --features /app/data/processed/features_itr_2011_2025.parquet \
  --output-dir /app/data/processed/models
```

### Scoring

```bash
# Score de uma empresa (saída JSON no stdout)
docker compose run --rm score \
  --cd-cvm 19348 \
  --features /app/data/processed/features_itr_2011_2025.parquet \
  --model-dir /app/data/processed/models/run_YYYYMMDD_HHMMSS

# Ranking completo
docker compose run --rm rank \
  --features /app/data/processed/features_itr_2011_2025.parquet \
  --model-dir /app/data/processed/models/run_YYYYMMDD_HHMMSS \
  --output /app/data/processed/ranking.csv
```

### Decisões de design

- **Multi-stage build**: o stage `builder` instala dependências; `train` e `inference` herdam dele. Mudanças no código não reinvalidam a camada de dependências.
- **CPU-only torch**: a imagem usa `torch` com índice `whl/cpu` — sem CUDA, ~800MB menor. Para GPU, troque o índice por `whl/cu121` no `Dockerfile`.
- **Usuário não-root**: ambas as imagens rodam como `appuser` (uid 1001).
- **Dados via volume**: `data/` nunca entra na imagem. Modelos e parquets são montados em runtime.
- **`.dockerignore`**: exclui `.venv/`, `data/`, `*.pt`, `*.pkl`, notebooks e cache — build context mínimo.
