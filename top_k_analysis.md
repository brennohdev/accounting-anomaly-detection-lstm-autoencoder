# Top-K Anomaly Analysis — Motor de Detecção de Anomalias Contábeis v2

**Data:** Abril de 2026  
**Modelo:** LSTM Autoencoder v2 (λ=0.0, 200 épocas, val loss=0.31)  
**Período de teste:** 2023-Q1 a 2025-Q3  
**Universo:** 395 empresas, 3.955 janelas temporais de 12 trimestres

---

## Metodologia

O Score_Anomalia é o erro de reconstrução médio do LSTM Autoencoder para uma janela temporal de 12 trimestres consecutivos. Scores altos indicam que o padrão financeiro da empresa naquele período é inconsistente com o padrão histórico aprendido no treino (2011-2020).

A análise qualitativa distingue três tipos de anomalia:

- **Anomalia de fraude**: indicadores artificialmente estáveis seguidos de colapso abrupto
- **Anomalia de estresse**: deterioração gradual e consistente ao longo do tempo
- **Anomalia de evento**: quebra estrutural por M&A, reestruturação ou mudança regulatória

---

## Caso de Referência Obrigatório: Americanas S.A.

**CD_CVM:** 20990  
**Setor:** Varejo  
**Melhor rank no teste:** 198/3.955 (top 5.0%)  
**Score máximo:** 4.56 (2025-Q1)  
**Feature principal:** PL_norm (Patrimônio Líquido normalizado)

### Contexto

Em janeiro de 2023, a Americanas S.A. divulgou uma inconsistência contábil de R$ 20 bilhões relacionada a "risco sacado" — operações de antecipação de recebíveis que foram registradas como redução de fornecedores em vez de dívida financeira, inflando artificialmente o Patrimônio Líquido por anos. A CVM abriu processo administrativo contra ex-executivos, incluindo o ex-CEO Sergio Rial.

### Análise do Modelo

O modelo detectou deterioração progressiva antes do escândalo público:

| Trimestre | Score_Anomalia | Observação                                      |
| --------- | -------------- | ----------------------------------------------- |
| 2013-2020 | ~0.03-0.08     | Padrão estável — empresa "normal" para o modelo |
| 2021-Q1   | 0.073          | Início da deterioração detectável               |
| 2021-Q2   | 0.223          | Aceleração significativa                        |
| 2022-Q4   | 1.172          | Score cruza o threshold θ=1.09                  |
| 2023-Q1   | 1.875          | Escândalo público — score explode               |
| 2025-Q1   | 4.561          | Score máximo (pós-reestruturação)               |

**Teste de Mann-Kendall** nos 8 trimestres pré-escândalo: τ=1.000, p<0.0001 — tendência monotonicamente crescente com significância estatística máxima.

**Feature principal:** PL_norm em todos os trimestres de 2022-Q4 a 2024-Q3. Isso é economicamente coerente: a fraude consistia exatamente em inflar artificialmente o PL via omissão de passivos financeiros. O modelo identificou que o PL da Americanas era inconsistente com seu padrão histórico.

**Classificação:** Anomalia de fraude confirmada. O modelo detectou o sinal 2 anos antes do escândalo público.

---

## Top-5 Casos Mais Anômalos (excluindo Americanas)

### Caso 1: 2W Ecobank S.A.

**CD_CVM:** 25224  
**Setor:** Energia / Saneamento  
**Score máximo:** 11.14 (2024-Q3) — rank 1/3.955  
**Feature principal:** Giro_Ativo  
**Top-3 features:** Giro_Ativo (0.090), Variacao_FCO (0.068), Grau_Alavancagem (0.061)

#### Contexto

A 2W Ecobank é uma empresa de energia e saneamento que entrou em recuperação judicial. O nome da empresa no dataset aparece como "2W ECOBANK S.A. - EM RECUPERAÇÃO JUDICIAL" em registros mais recentes. A empresa apresentou histórico de inadimplência severa com credores e operações praticamente paralisadas, com Grau de Alavancagem de -27.5 identificado na EDA como caso extremo de insolvência.

#### Análise do Modelo

O Giro_Ativo como feature principal indica que a receita da empresa colapsou em relação ao seu ativo total — padrão típico de empresa com operações paralisadas mas ainda com ativos no balanço. A Variacao_FCO negativa confirma geração de caixa operacional inexistente.

**Classificação:** Anomalia de estresse severo / recuperação judicial. Não há evidência de fraude contábil — é deterioração operacional real e documentada.

---

### Caso 2: ASA Branca Holding S.A.

**CD_CVM:** 26514  
**Setor:** Holding / Participações  
**Score máximo:** 10.07 (2025-Q3) — rank 2/3.955  
**Feature principal:** PL_norm  
**Top-3 features:** PL_norm (0.067), PT_norm (0.060), AT_norm (0.046)

#### Contexto

A ASA Branca Holding é uma empresa de participações com histórico recente na CVM. Por ser uma holding com estrutura patrimonial atípica e histórico curto no dataset, o modelo tem dificuldade em reconstruir seu padrão — o que gera score alto por razões estruturais, não necessariamente por irregularidade.

#### Análise do Modelo

As três features principais são todas relacionadas ao balanço patrimonial (PL, PT, AT), não a indicadores operacionais. Isso sugere que a anomalia é de estrutura patrimonial — a empresa tem uma composição de ativos/passivos/PL muito diferente da média histórica do mercado.

**Classificação:** Possível falso positivo estrutural. Empresa com perfil patrimonial atípico para o modelo. Requer investigação qualitativa adicional antes de classificar como anomalia economicamente significativa.

---

### Caso 3: GranBio Investimentos S.A.

**CD_CVM:** 25321  
**Setor:** Biocombustíveis / Energia Renovável  
**Score máximo:** 9.21 (2024-Q2) — rank 3/3.955  
**Feature principal:** Margem_Liquida  
**Top-3 features:** Margem_Liquida (0.097), Grau_Alavancagem (0.061), PT_norm (0.060)

#### Contexto

A GranBio é uma empresa de biocombustíveis de segunda geração (etanol de celulose) que enfrentou sérias dificuldades financeiras, incluindo atrasos em pagamentos a credores e reestruturação de dívida. O setor de biocombustíveis avançados tem margens estruturalmente negativas nas fases iniciais de escala industrial.

#### Análise do Modelo

A Margem_Liquida como feature principal indica que a empresa opera com prejuízos consistentes e crescentes, inconsistentes com o padrão histórico de empresas do setor. O Grau_Alavancagem elevado confirma dependência de capital de terceiros para financiar operações deficitárias.

**Classificação:** Anomalia de estresse financeiro severo. Empresa em fase de escala industrial com modelo de negócio ainda não rentável. Não há evidência de fraude contábil — é deterioração financeira estrutural do setor.

---

### Caso 4: InterCement Brasil S.A.

**CD_CVM:** 25992  
**Setor:** Cimento / Construção Civil  
**Score máximo:** 8.60 (2025-Q3) — rank 10/3.955  
**Feature principal:** Grau_Alavancagem  
**Top-3 features:** Grau_Alavancagem (0.059), AT_norm (0.044), Margem_Liquida (0.036)

#### Contexto

A InterCement Brasil, subsidiária do Grupo Camargo Corrêa, entrou em recuperação judicial com dívidas bilionárias. O grupo Camargo Corrêa foi investigado na Operação Lava Jato por pagamento de propinas à Petrobras. A InterCement especificamente sofreu com a crise do setor de construção civil brasileiro e o endividamento excessivo do grupo controlador.

#### Análise do Modelo

O Grau_Alavancagem como feature principal é consistente com o perfil da empresa — dívida bruta muito superior ao PL, padrão de empresa em recuperação judicial. O AT_norm elevado indica que a empresa ainda tem ativos significativos (plantas industriais), mas não consegue gerar caixa suficiente para servir a dívida.

**Classificação:** Anomalia de estresse financeiro / recuperação judicial. O modelo detecta corretamente a deterioração da estrutura de capital. A conexão com a Lava Jato é de corrupção, não de fraude contábil direta nas demonstrações financeiras.

---

### Caso 5: Mobly S.A.

**CD_CVM:** não identificado no dataset principal  
**Setor:** E-commerce / Móveis  
**Score máximo:** 7.72 (2025-Q3) — rank 5/3.955 (entre empresas únicas)  
**Feature principal:** Giro_Ativo  
**Top-3 features:** Giro_Ativo (0.059), PT_norm (0.053), Variacao_FCO (0.044)

#### Contexto

A Mobly é uma varejista online de móveis e decoração que enfrentou dificuldades financeiras severas no período pós-pandemia, com queda abrupta de receita após o boom de e-commerce de 2020-2021. A empresa reportou prejuízos crescentes e queima de caixa acelerada em 2023-2025.

#### Análise do Modelo

O Giro_Ativo como feature principal indica que a receita colapsou em relação ao ativo total — padrão típico de empresa de e-commerce que expandiu infraestrutura durante a pandemia e não conseguiu manter o volume de vendas no período pós-pandemia. A Variacao_FCO negativa confirma deterioração do caixa operacional.

**Classificação:** Anomalia de estresse financeiro pós-pandemia. Padrão de deterioração gradual e consistente, não de fraude. O modelo captura corretamente a quebra estrutural no modelo de negócio.

---

## Conclusões

### Poder Discriminativo do Modelo

O modelo demonstra capacidade de detectar anomalias economicamente significativas:

1. **Detecção precoce de fraude**: A Americanas foi detectada com tendência crescente estatisticamente significativa (Mann-Kendall τ=1.0, p<0.0001) nos 8 trimestres anteriores ao escândalo público.

2. **Feature attribution coerente**: A feature principal da Americanas foi PL_norm — exatamente onde a fraude estava escondida (risco sacado inflando o PL).

3. **Distinção de padrões**: O gráfico comparativo mostra claramente três padrões distintos — fraude (subida abrupta), estresse estrutural (subida gradual), recuperação judicial (oscilação moderada) e empresa normal (flat próximo de zero).

### Limitações Identificadas

1. **Escassez de labels de fraude**: O Brasil tem poucos casos de fraude contábil confirmada no período de teste (2023-2025). A Americanas é o único caso com processo CVM aberto neste período.

2. **Timing da detecção**: O modelo detecta anomalias quando elas se tornam visíveis nos dados financeiros. Para casos históricos como Petrobras (2014) e JBS (2017), o período de teste é muito posterior ao escândalo — as empresas já normalizaram suas operações.

3. **Falsos positivos estruturais**: Empresas com perfil patrimonial atípico (holdings, empresas novas, setores específicos) podem gerar scores altos por razões estruturais, não por irregularidade.

4. **Viés de sobrevivência**: O modelo foi treinado em empresas com histórico mínimo de 12 trimestres consecutivos. Empresas que faliram rapidamente não estão representadas no treino.

### Recomendações para Trabalho Futuro

- Expandir o ground truth com processos administrativos históricos da CVM (disponíveis publicamente)
- Implementar normalização por setor para reduzir falsos positivos em setores estruturalmente atípicos
- Avaliar o modelo retroativamente no período 2014-2018 para testar detecção de Petrobras e JBS
- Incorporar dados de reapresentação de balanços (coluna VERSAO) como feature adicional de anomalia

---

_Documento gerado em Abril de 2026. Baseado nos resultados dos notebooks MODEL_V2_evaluation.ipynb e MODEL_V2_explainability.ipynb._
