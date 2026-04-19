# Detecção de Anomalias Contábeis em Companhias Abertas Brasileiras

> **LSTM Autoencoder com Restrição de Domínio Contábil aplicado a dados trimestrais da CVM**

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11+-red.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research%20v2-orange.svg)]()

---

## Visão Geral

Este projeto implementa um sistema de detecção de anomalias contábeis não supervisionado para companhias abertas brasileiras, utilizando dados públicos da Comissão de Valores Mobiliários (CVM). O modelo aprende o padrão histórico "normal" de cada empresa e sinaliza quando o comportamento financeiro se desvia significativamente desse padrão.

**Resultado principal:** O modelo detectou a Americanas S.A. no **top 5% do ranking de anomalias** no conjunto de teste (2023-2025), com **AUC-ROC de 0.914** [IC 95%: 0.888, 0.942]. O teste de Mann-Kendall confirmou tendência crescente estatisticamente significativa nos **8 trimestres anteriores ao escândalo** (τ=1.000, p<0.0001).

---

## Motivação

A detecção de irregularidades contábeis no Brasil ainda depende majoritariamente de revisão manual por auditores. O escândalo da Americanas S.A. (janeiro de 2023), que revelou uma inconsistência contábil de R$20 bilhões em "risco sacado", expôs a fragilidade dos mecanismos de detecção existentes.

**Pergunta de pesquisa:**

> É possível detectar automaticamente anomalias estruturais em séries temporais de demonstrações financeiras de companhias abertas brasileiras, sem dados rotulados de fraude, utilizando um modelo de aprendizado profundo treinado exclusivamente em padrões históricos normais?

---

## Linha de Raciocínio

```
Dados brutos CVM (ITR)
        ↓
   Pipeline ITR
   (ingestão + feature engineering)
        ↓
   8 features por trimestre
   (5 ratios financeiros + AT/PT/PL normalizados)
        ↓
   Janelas temporais k=12 trimestres
   (deslizantes, consecutivas, sem lacunas)
        ↓
   LSTM Autoencoder v2
   (encoder → vetor latente → decoder)
        ↓
   Score_Anomalia = MSE(x, x̂)
        ↓
   Ranking de empresas + Gradient Attribution
   (qual feature mais contribuiu para a anomalia?)
```

A hipótese central é que uma empresa que manipula resultados mantém indicadores artificialmente estáveis por anos — e quando a fraude é revelada, o colapso é abrupto. O LSTM aprende o padrão temporal "normal" e não consegue reconstruir a quebra estrutural, gerando erro de reconstrução alto.

---

## Arquitetura do Modelo

### LSTM Autoencoder v2

```
Entrada: x ∈ ℝ^(batch × 12 × 8)
         12 trimestres × 8 features por timestep

Encoder:
  LSTM(input=8, hidden=64, layers=2, dropout=0.1)
  → h ∈ ℝ^(batch × 64)  [último hidden state]

Decoder:
  RepeatVector: h → ℝ^(batch × 12 × 64)
  LSTM(input=64, hidden=64, layers=2, dropout=0.1)
  Linear(64 → 8)
  → x̂ ∈ ℝ^(batch × 12 × 8)

Score_Anomalia = (1/96) Σ (x_ij - x̂_ij)²
```

### Features de Entrada

| Índice | Feature           | Fórmula                       | Contas CVM                 |
| ------ | ----------------- | ----------------------------- | -------------------------- |
| 0      | Liquidez_Corrente | AC / PC                       | 1.01 / 2.01                |
| 1      | Grau_Alavancagem  | (Emp_CP + Emp_LP) / PL        | (2.01.04 + 2.02.01) / 2.03 |
| 2      | Margem_Liquida    | LL / RL                       | 3.11 / 3.01                |
| 3      | Variacao_FCO      | FCO*t − FCO*{t−4} (YoY)       | 6.01                       |
| 4      | Giro_Ativo        | RL / AT                       | 3.01 / 1                   |
| 5      | AT_norm           | z-score(AT_bruto) por empresa | 1                          |
| 6      | PT_norm           | z-score(PT_bruto) por empresa | 2 − 2.03                   |
| 7      | PL_norm           | z-score(PL_bruto) por empresa | 2.03                       |

**Nota:** A Variacao_FCO é calculada YoY (mesmo trimestre, ano anterior) para eliminar sazonalidade estrutural, confirmada pelo teste de Kruskal-Wallis (p=0.0003).

---

## Custom Loss Function

A função de custo combina erro de reconstrução com penalidade por violação da identidade contábil A = P + PL:

$$\mathcal{L}_{total} = \mathcal{L}_{MSE} + \lambda \cdot \frac{1}{T} \sum_{t=1}^{T} \frac{|\hat{A}_t - (\hat{P}_t + \hat{PL}_t)|}{|\hat{A}_t|}$$

onde:

- $\mathcal{L}_{MSE} = \frac{1}{T \cdot F} \sum_{t,f} (x_{tf} - \hat{x}_{tf})^2$
- $\hat{A}_t, \hat{P}_t, \hat{PL}_t$ são os valores reconstruídos de AT, PT e PL **desnormalizados** para a escala original
- $\lambda$ é o peso da penalidade contábil (ablation study: λ ∈ {0, 0.01, 0.1, 0.5, 1.0})
- A penalidade é **relativa** (adimensional) — invariante à escala monetária das empresas

**Resultado do ablation study:**

| λ    | AUC-ROC | IC 95%         | Rank Americanas (val) |
| ---- | ------- | -------------- | --------------------- |
| 0.0  | 0.716   | [0.522, 0.832] | 147/2385              |
| 0.01 | 0.714   | [0.520, 0.831] | 146/2385              |
| 0.1  | 0.725   | [0.532, 0.855] | 121/2385              |
| 0.5  | 0.732   | [0.527, 0.867] | 124/2385              |
| 1.0  | 0.702   | [0.491, 0.853] | 114/2385              |

---

## Dados

- **Fonte:** [Portal de Dados Abertos da CVM](https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/ITR/DADOS/)
- **Tipo:** ITR (Informações Trimestrais) — dados trimestrais obrigatórios
- **Período:** 2011-Q1 a 2025-Q4
- **Universo:** 725 empresas únicas, 22.664 registros, 62 trimestres
- **Elegíveis (≥12 trimestres consecutivos):** 576 empresas

### Splits Temporais

```
2011-Q1 ──────────────────── 2020-Q4 | 2021-Q1 ──── 2022-Q4 | 2023-Q1 ──── 2025-Q3
         TREINO (8.380 janelas)        VALIDAÇÃO (2.385)       TESTE (3.955)
```

O split é feito pela data do **último trimestre** da janela — metodologicamente correto para séries temporais.

---

## Resultados

### Comparação de Modelos — Conjunto de Teste (2023-2025)

| Modelo                      | AUC-ROC   | IC 95%             | Precision@50 |
| --------------------------- | --------- | ------------------ | ------------ |
| **LSTM v2 (este trabalho)** | **0.914** | **[0.888, 0.942]** | **0.020**    |
| Isolation Forest            | 0.471     | [0.421, 0.518]     | 0.000        |
| Z-score Univariado          | 0.231     | [0.193, 0.272]     | 0.000        |

Métricas calculadas com Bootstrap IC 95% (n=1000 reamostras).

### Curva de Aprendizado

![Training Curve](data/processed/training_curve_v2.png)

_Train loss: 0.063 | Val loss: 0.309 (200 épocas, early stopping)_

### Distribuição do Score de Anomalia — Validação

![Threshold Distribution](data/processed/threshold_distribution_v2.png)

_Threshold θ = 1.09 (percentil 95 da validação). 120/2.385 janelas acima do threshold._

---

## Detecção Precoce — Americanas S.A.

### Série Temporal do Score_Anomalia (2013-2025)

![Americanas Timeline](data/processed/americanas_score_timeline.png)

O modelo manteve score próximo de zero de 2013 a 2020 (empresa "normal"). Em 2021, o score começa a crescer — **2 anos antes do escândalo público** de janeiro de 2023.

**Teste de Mann-Kendall (8 trimestres pré-escândalo, 2021-Q1 a 2022-Q4):**

- τ = 1.000 (correlação monotônica perfeita)
- p-value < 0.0001
- **Conclusão:** Tendência crescente estatisticamente significativa antes do escândalo

### Comparação de Padrões Temporais

![Score Comparison](data/processed/score_comparison_companies.png)

O gráfico revela três padrões distintos:

- **Americanas (fraude):** Score baixo por anos → subida abrupta em 2021-2022 → explosão em 2023
- **GOL (estresse estrutural):** Subida gradual e contínua desde 2020
- **Light (recuperação judicial):** Oscilação moderada, sem tendência clara
- **Vale (referência):** Flat próximo de zero ao longo de todo o período

---

## Explainability — Gradient Attribution

### Heatmap de Attribution Score — Top 50 Anomalias

![Attribution Heatmap](data/processed/attribution_heatmap_top50.png)

O Attribution Score é calculado como:

$$\text{Attribution}[f] = \frac{1}{T} \sum_{t=1}^{T} \left| \frac{\partial \mathcal{L}}{\partial x_{tf}} \right|$$

Indica qual feature mais contribuiu para o Score_Anomalia de cada empresa.

### Attribution Temporal — Americanas S.A.

![Americanas Attribution](data/processed/americanas_attribution_temporal.png)

**Feature principal da Americanas (2022-Q4 a 2024-Q3): PL_norm**

Interpretação econômica: a fraude consistia em omitir R$20 bilhões em "risco sacado" fora do balanço, inflando artificialmente o Patrimônio Líquido. O modelo identificou que o PL da Americanas era inconsistente com seu padrão histórico — exatamente onde a fraude estava escondida.

**Estabilidade do Attribution Score:**

- Spearman ρ médio (ruído N(0,0.01)): **0.999**
- % com ρ > 0.8: **100%**

### Heatmap Panorâmico — Score_Anomalia por Empresa e Trimestre

![Anomaly Heatmap](data/processed/heatmap_anomaly_test.png)

---

## Análise Exploratória dos Dados ITR

### Sazonalidade (Kruskal-Wallis entre Q1/Q2/Q3)

![Seasonality](data/processed/eda_itr_seasonality.png)

| Feature           | p-valor | Sazonalidade |
| ----------------- | ------- | ------------ |
| Liquidez_Corrente | 0.6565  | Não          |
| Grau_Alavancagem  | 0.6904  | Não          |
| Margem_Liquida    | 0.0057  | **Sim**      |
| Variacao_FCO      | 0.0003  | **Sim**      |
| Giro_Ativo        | <0.0001 | **Sim**      |

Justificativa para o cálculo YoY da Variacao_FCO.

### ACF e PACF da Mediana do Mercado

![ACF PACF](data/processed/eda_itr_acf_pacf.png)

### Cobertura Temporal por Empresa

![Coverage](data/processed/eda_itr_coverage.png)

576 empresas com ≥12 trimestres consecutivos — ganho de 70% em relação à v1 (339 empresas com dados anuais).

### Comparação ITR vs DFP

![ITR vs DFP](data/processed/eda_itr_vs_dfp.png)

---

## Quickstart

```bash
# 1. Instalar o pacote em modo editável (inclui dependências de dev)
pip install -e ".[dev]"

# 2. Processar dados ITR da CVM (requer CSVs em data/raw/)
anomaly-pipeline ingest --anos-inicio 2011 --anos-fim 2025

# 3. Treinar o modelo
anomaly-train --features data/processed/features_itr_2011_2025.parquet \
              --output-dir data/processed/models/run_novo

# 4. Obter ranking de anomalias
anomaly-rank --features data/processed/features_itr_2011_2025.parquet \
             --model-dir data/processed/models/run_novo \
             --output ranking.csv
```

---

## Arquitetura

```mermaid
flowchart LR
    A["CSVs CVM\ndata/raw/"] -->|"pipeline_itr.py"| B["features.parquet\ndata/processed/"]
    B -->|"train_service.py\n+ normalizer.py"| C["model.pt\nnorm_params.pkl\nrun_metadata.json"]
    B -->|"inference_service.py"| D["AnomalyDetector"]
    C -->|"carrega"| D
    D -->|"rank()"| E["ranking.csv"]
```

---

## Estrutura do Projeto

```
anomaly-detection-CVM/
├── config.yaml                        # Configuração centralizada
├── pyproject.toml                     # Pacote instalável com entry points
├── CONTRIBUTING.md                    # Guia de contribuição
│
├── src/                               # Pacote Python instalável
│   ├── domain/                        # Regras de negócio — sem dependências externas
│   │   ├── entities.py                # Dataclasses: AnomalyResult, RunMetadata, Window
│   │   ├── model.py                   # LSTMAutoencoderV2 + custom loss
│   │   ├── normalizer.py              # CompanyNormalizer z-score
│   │   ├── attribution.py             # Gradient attribution
│   │   ├── evaluation.py              # Métricas e bootstrap IC
│   │   └── pipeline_itr.py            # Feature engineering ITR
│   │
│   ├── application/                   # Casos de uso — orquestra o domínio
│   │   ├── train_service.py           # Loop de treinamento end-to-end
│   │   ├── inference_service.py       # AnomalyDetector — scoring e ranking
│   │   └── pipeline_service.py        # Ingestão e feature engineering
│   │
│   ├── interface/cli/                 # Entry points da CLI
│   │   ├── pipeline_cmd.py            # anomaly-pipeline ingest / validate
│   │   ├── train_cmd.py               # anomaly-train
│   │   ├── score_cmd.py               # anomaly-score / anomaly-rank
│   │   └── runs_cmd.py                # anomaly-runs list / compare
│   │
│   └── infrastructure/                # I/O concreto
│       ├── config.py                  # Carrega config.yaml → Config tipado
│       ├── repositories.py            # Leitura/escrita de parquets e artefatos
│       └── experiment.py              # Rastreabilidade de runs
│
├── tests/                             # Testes unitários, de propriedade e integração
├── notebooks/
│   ├── README.md                      # Ordem de execução e propósito
│   ├── model_v1/                      # Exploração inicial (DFP anual)
│   └── model_v2/                      # Modelo final (ITR trimestral)
│
└── data/
    ├── raw/                           # CSVs CVM por ano (não versionados)
    └── processed/
        ├── features_itr_*.parquet
        └── models/
            └── run_{YYYYMMDD_HHMMSS}/
                ├── model.pt
                ├── normalization_params.pkl
                ├── training_metrics.json
                └── run_metadata.json
```

---

## Comandos CLI

Todos os comandos aceitam `--config PATH` para especificar um config alternativo ao `config.yaml` padrão.

### anomaly-pipeline

```bash
# Ingerir dados ITR da CVM e gerar features.parquet
anomaly-pipeline ingest --anos-inicio 2011 --anos-fim 2025

# Validar qualidade de um parquet de features existente
anomaly-pipeline validate --input data/processed/features_itr_2011_2025.parquet
```

### anomaly-train

```bash
# Treinar o modelo completo
anomaly-train --features data/processed/features_itr_2011_2025.parquet \
              --output-dir data/processed/models/run_novo

# Validar dataset sem treinar (dry-run)
anomaly-train --features data/processed/features_itr_2011_2025.parquet \
              --output-dir /tmp/dry \
              --dry-run

# Continuar treinamento a partir de checkpoint
anomaly-train --features data/processed/features_itr_2011_2025.parquet \
              --output-dir data/processed/models/run_novo \
              --resume data/processed/models/run_anterior
```

### anomaly-score

```bash
# Score de uma empresa específica (saída JSON no stdout)
anomaly-score --cd-cvm 19348 \
              --features data/processed/features_itr_2011_2025.parquet \
              --model-dir data/processed/models/run_novo
```

### anomaly-rank

```bash
# Ranking completo de todas as empresas elegíveis
anomaly-rank --features data/processed/features_itr_2011_2025.parquet \
             --model-dir data/processed/models/run_novo \
             --output ranking.csv
```

### anomaly-runs

```bash
# Listar todas as execuções de treinamento
anomaly-runs list

# Comparar duas execuções lado a lado
anomaly-runs compare --run-a data/processed/models/run_a \
                     --run-b data/processed/models/run_b
```

---

## Como Reproduzir (Pesquisa)

### 1. Instalar dependências

```bash
pip install -e ".[dev]"
```

### 2. Baixar e processar dados ITR

```bash
anomaly-pipeline ingest --anos-inicio 2011 --anos-fim 2025
```

### 3. Executar notebooks em ordem

Veja [`notebooks/README.md`](notebooks/README.md) para a ordem de execução e propósito de cada notebook.

### Reprodutibilidade

Seeds fixos em todas as operações estocásticas:

```python
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
```

---

## Limitações

1. **Escassez de labels de fraude:** A Americanas é o único caso de fraude contábil confirmada com processo CVM no período de teste (2023-2025). O AUC-ROC é matematicamente válido mas estatisticamente frágil com 1 positivo.

2. **Timing da detecção:** O modelo detecta anomalias quando elas se tornam visíveis nos dados financeiros. Casos históricos como Petrobras (2014) e JBS (2017) têm scores baixos no período de teste porque as empresas já normalizaram suas operações.

3. **Falsos positivos estruturais:** Empresas com perfil patrimonial atípico (holdings, empresas novas) podem gerar scores altos por razões estruturais, não por irregularidade.

4. **Setor financeiro excluído:** Bancos e seguradoras usam plano de contas COSIF incompatível com as features implementadas.

---

## Referências

- Schreyer, M. et al. (2017). _Detection of Anomalies in Large Scale Accounting Data using Deep Autoencoder Networks_. arXiv:1709.05254
- Schreyer, M. et al. (2019). _Detection of Accounting Anomalies in the Latent Space using Adversarial Autoencoder Neural Networks_. arXiv:1908.00734
- Hochreiter, S., & Schmidhuber, J. (1997). _Long Short-Term Memory_. Neural Computation, 9(8), 1735-1780.
- DeLong, E.R. et al. (1988). _Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves_. Biometrics, 44(3), 837-845.
- CVM. Portal de Dados Abertos. https://dados.cvm.gov.br

---

_Pesquisa conduzida em Abril de 2026. Dados: CVM Portal de Dados Abertos (domínio público)._
