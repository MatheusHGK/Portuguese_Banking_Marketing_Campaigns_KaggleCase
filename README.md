# Case Comgas — Priorização de clientes para campanha de marketing bancário

Case técnico de modelagem em Python com a base **Bank Marketing** ([Kaggle](https://www.kaggle.com/datasets/abdelazizsami/bank-marketing), `bank-full.csv`, 45.211 clientes). O objetivo é prever quais clientes têm mais chance de **contratar um depósito a prazo** depois de uma ligação de telemarketing e, com isso, **ordenar a lista da campanha** para ligar primeiro para quem tem mais chance de comprar.

O repositório cobre o ciclo completo: análise exploratória, preparação dos dados, comparação de modelos, avaliação no teste guardado, interpretação (SHAP) e o deploy do modelo campeão como API no Databricks.

---

## Resultado em uma frase

> Ligando para os **20% de clientes com maior chance**, a campanha alcança **62% das contratações**, com custo por venda de **R$ 1,38** contra **R$ 4,27** ligando para todos.

| Indicador | Valor |
| --- | --- |
| Modelo campeão | CatBoost (base v4, 390 árvores, profundidade 6) |
| PR-AUC no K-fold (5 partes) | 0,455 |
| PR-AUC no teste guardado (20%) | 0,459 |
| ROC-AUC no teste guardado | 0,804 |
| Lista aleatória (referência) | PR-AUC 0,117, igual à taxa de conversão |
| Ganho sobre uma lista aleatória | cerca de **3,9 vezes** |
| Conversão nos 10% de maior chance | 53,3% (4,6 vezes a média) |

---

## Estrutura do repositório

```
Recomendação - Case COMGAS/
│
├── Notebooks_EDA_Treinamento/
│   ├── 01_analise_exploratoria.ipynb      ← EDA e padrões de negócio
│   └── 02_treinamento.ipynb               ← preparação, modelos, avaliação e SHAP
│
├── Bases testadas durante o treinamento/  ← gerada pelo 02_treinamento
│   ├── v0_base.csv
│   ├── v1_sem_month.csv
│   ├── v2_sem_redundantes.csv
│   ├── v3_sem_baixa_associacao.csv
│   ├── v4_novas_features.csv              ← base do modelo campeão
│   ├── v5_mes_ciclico.csv
│   └── v6_combinacoes_categoricas.csv
│
├── Resultados do treinamento/             ← gerada pelo 02_treinamento
│   ├── modelo_campeao.joblib              ← artefato usado no deploy
│   ├── metadados_modelo.json              ← parâmetros, base e métricas do campeão
│   ├── curvas_etapa1_arvores.csv          ← curva de PR-AUC por número de árvores
│   ├── resultados_etapa1_arvores.csv      ← melhor nº de árvores por modelo e base
│   ├── resultados_etapa2_profundidade.csv ← melhor profundidade por modelo
│   ├── resultados_finais.csv              ← treino, K-fold e holdout dos finalistas
│   ├── comparativo_logistica.csv          ← baseline de regressão logística
│   ├── resultados_lookalike.csv           ← variantes de kNN (lookalike)
│   └── comparativo_geral.csv              ← todos os modelos lado a lado
│
└── Deploy Databricks/
    ├── Deploy_Modelo_Comgas.ipynb         ← versão para leitura (GitHub, Jupyter)
    └── Deploy_Modelo_Comgas.dbc           ← versão para importar no Databricks
```

---

## Ordem de leitura e execução

```
01_analise_exploratoria  →  02_treinamento  →  Deploy_Modelo_Comgas
   (entender os dados)      (gerar bases,        (publicar o modelo
                             modelos e            campeão como API)
                             resultados)
```

### 1. `01_analise_exploratoria.ipynb`

Análise da base antes de qualquer modelo. Principais achados:

- **Base desbalanceada:** só 11,7% dos clientes contratam. Por isso a acurácia não serve como métrica (um modelo que diz "não" para todos acerta 88%).
- **`duration` é vazamento:** a duração da ligação explica quase todo o resultado (ligações acima de 10 minutos convertem 48%), mas só existe **depois** do contato. Ela fica fora do modelo.
- **A base está em ordem de data, mas não tem ano.** O ano é reconstruído pela virada de mês (`2008 + (num_mes.diff() < 0).cumsum()`). A conversão sobe de 5% em 2008 para 52% em 2010, enquanto o volume de ligações cai: a época pesa tanto quanto o perfil do cliente.
- **Insistência tem limite:** da 5ª tentativa em diante estão 41% das ligações e só 7% das vendas.
- **Saldo × dívida:** saldo alto só aumenta a conversão em quem não tem empréstimo. Com habitacional e pessoal juntos, a conversão fica em torno de 6% em qualquer faixa de saldo.
- **Quem já contratou antes** (`poutcome = success`) converte muito acima da média.

O notebook usa o **lift ajustado pelo ano** para separar o efeito do perfil do efeito da época, e cada padrão vem com a tradução para ação de negócio.

### 2. `02_treinamento.ipynb`

Do dado preparado ao modelo campeão, em seções:

1. **Preparação comum:** retirada de `duration`, criação de `contatado_antes` (`pdays != -1`), alvo em 0/1. O valor `unknown` é mantido como categoria (ele carrega informação, como o canal de contato não registrado).
2. **Sete variações de base** (v0 a v6), salvas em `Bases testadas durante o treinamento/`:

   | Base | O que muda | Por quê |
   | --- | --- | --- |
   | v0 | base completa | referência |
   | v1 | sem `month` | medir o peso da época |
   | v2 | sem `pdays` | redundante com `previous` e `contatado_antes` |
   | v3 | sem `default` e `day` | baixa associação com o alvo na EDA |
   | v4 | + `dividas` e `saldo_negativo` | padrão saldo × dívida da EDA entregue pronto |
   | v5 | mês em seno e cosseno | tratar o mês como ciclo |
   | v6 | pares entre `poutcome`, `contact`, `housing` e `loan` | interações explícitas |

3. **Separação:** holdout estratificado de 20% (seed 42), igual para todas as bases, e K-fold estratificado com 5 partes no restante.
4. **Parametrização em duas etapas** para LightGBM, XGBoost e CatBoost (todos com categóricas nativas):
   - Etapa 1: taxa de aprendizado 0,05 e profundidade 6 travadas; o número de árvores cresce de 10 em 10 até a melhora ficar abaixo de 0,08% por 10 passos.
   - Etapa 2: com as árvores fixas, a profundidade vai de 3 a 10, parando quando a melhora fica abaixo de 0,25% por 2 passos.
   - O campeão é escolhido pelo **K-fold**; o holdout só confirma.
5. **Avaliação no holdout:** PR-AUC, ROC-AUC, curva de ganho, conversão por faixa da lista e matriz de confusão em dois cortes (50% de chance e os 20% de maior chance).
6. **Engenharia reversa:** importância nativa e SHAP (geral e por variável), para mostrar o que aumenta e o que reduz a chance de contratar.
7. **Baseline de regressão logística:** com log em `balance`, `campaign`, `previous` e `pdays`, escala e one-hot. Serve para medir quanto o boosting acrescenta.
8. **Lookalike (kNN):** quatro variantes, incluindo uma com distância ponderada pela importância do boosting.
9. **Conclusão.**

#### Por que essas escolhas

| Decisão | Motivo |
| --- | --- |
| **PR-AUC** como métrica principal | Com 11,7% de positivos, a PR-AUC mede o que importa para a campanha: quão concentrados os compradores ficam no topo da lista. A ROC-AUC fica como complemento, porque é otimista em bases desbalanceadas (Saito & Rehmsmeier, 2015). |
| **Sem reamostragem** (SMOTE, undersampling) | Distorce as probabilidades e não melhora a ordenação (van den Goorbergh et al., 2022). O modelo aprende a proporção real. |
| **Sem log e sem escala** nas árvores | Árvores só usam a ordem dos valores; transformar não muda nada. Log e escala ficam só na logística. |
| **Corte definido pelo negócio** | O corte de 50% contata só 4% da base e perde 75% das vendas. O tamanho da lista sai do custo por contato e da capacidade do time. |

#### Resultados finais

| Modelo | Base | Árvores | Profundidade | PR-AUC K-fold | PR-AUC holdout | ROC-AUC holdout |
| --- | --- | --- | --- | --- | --- | --- |
| **CatBoost (campeão)** | v4 | 390 | 6 | **0,455** | 0,459 | 0,804 |
| LightGBM | v6 | 150 | 5 | 0,452 | 0,464 | 0,807 |
| XGBoost | v0 | 100 | 6 | 0,451 | 0,462 | 0,806 |
| Regressão logística | v0 | – | – | 0,407 | 0,413 | 0,772 |
| Lookalike (kNN com pesos do boosting) | – | – | – | 0,418 | 0,425 | – |

Os três boostings ficam praticamente empatados; o CatBoost foi escolhido por ter o melhor K-fold e a menor distância entre treino e validação. O resultado está no nível dos melhores trabalhos públicos com esta base sem `duration` (PR-AUC entre 0,456 e 0,470).

---

## 3. Deploy no Databricks

A pasta `Deploy Databricks/` tem o **mesmo notebook em dois formatos**:

| Arquivo | Para que serve |
| --- | --- |
| `Deploy_Modelo_Comgas.ipynb` | Leitura. Abre no GitHub, no Jupyter ou no VS Code com as saídas da execução visíveis. |
| `Deploy_Modelo_Comgas.dbc` | **Importação no próprio Databricks**, para quem quiser reproduzir o deploy na sua workspace. |

**Por que existe o `.dbc`:** é o formato de exportação nativo do Databricks. Importado na workspace (*Workspace → Import → arquivo `.dbc`*), ele volta exatamente como foi feito: células, comandos mágicos (`%pip`), ordem de execução e formatação, sem nenhuma conversão no meio. Isso minimiza a chance de erro na hora de rodar o deploy em outro ambiente. O `.ipynb` também pode ser importado, mas passa por uma conversão de formato.

### O que o notebook faz

```
modelo_campeao.joblib (Volume do Unity Catalog)
        │
        ▼
Wrapper MLflow ── recebe as 15 colunas originais
        │         calcula contatado_antes, dividas e saldo_negativo
        │         devolve a chance de contratar
        ▼
Validação em ambiente isolado (uv) ── previsão igual à local
        │
        ▼
Registro no Unity Catalog ── workspace.case_comgas.modelo_campeao
        │
        ▼
Endpoint de Model Serving ── modelo-campeao-comgas (CPU Small, scale-to-zero)
        │
        ▼
Teste real da API ── previsão igual à local
```

### Como reproduzir

1. Importar `Deploy_Modelo_Comgas.dbc` na workspace.
2. Subir `Resultados do treinamento/modelo_campeao.joblib` para um **Volume** do Unity Catalog (*Catalog Explorer → `workspace` → schema `case_comgas` → Create Volume `modelo_comgas` → Upload*).
3. Ajustar `CAMINHO_MODELO` na primeira célula de código, se o volume tiver outro caminho.
4. **Run All.** O registro e o endpoint são criados automaticamente.

### Como chamar a API

Entrada: as 15 colunas originais do cliente, sem `duration`. As variáveis derivadas são calculadas dentro do modelo.

```bash
curl -X POST https://<SEU_WORKSPACE>/serving-endpoints/modelo-campeao-comgas/invocations \
  -H "Authorization: Bearer <SEU_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{"dataframe_records": [{"age": 42, "job": "management", "marital": "married", "education": "tertiary", "default": "no", "balance": 1500, "housing": "yes", "loan": "no", "contact": "cellular", "day": 15, "month": "may", "campaign": 2, "pdays": -1, "previous": 0, "poutcome": "unknown"}]}'
```

Resposta:

```json
{"predictions": [{"previsao": 0, "probabilidade_evento": 0.0867, "probabilidade_nao_evento": 0.9133}]}
```

- `probabilidade_evento` é a chance de contratar e é o campo usado para **ordenar a lista**.
- `previsao` aplica o corte padrão de 50% e serve só como referência técnica.
- O cliente do exemplo tem 8,7% de chance, abaixo da média (11,7%) e do corte dos 20% de maior chance (12,3%): ficaria fora da lista priorizada.

---

## Como rodar os notebooks de EDA e treinamento

**Requisitos:** Python 3.10 ou superior.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn lightgbm xgboost catboost shap kagglehub joblib
```

- A base é baixada automaticamente com `kagglehub` (é preciso ter credenciais do Kaggle configuradas).
- No `02_treinamento.ipynb`, ajustar `PASTA_BASES` (e a pasta de resultados ao lado) para um caminho da máquina. As pastas `Bases testadas durante o treinamento/` e `Resultados do treinamento/` são recriadas pelo notebook.
- Seed fixa em 42 em todas as etapas, para que os resultados se repitam.
- A parametrização completa dos três modelos nas sete bases leva algum tempo; o tempo depende da máquina.

---

## Limitações e próximos passos

- **Validação cronológica:** o teste guardado é aleatório. Treinar no passado e testar nos meses mais recentes dá uma estimativa mais honesta para campanhas futuras; um trabalho com esta base mostra queda de ROC-AUC de 0,81 para 0,71 nesse cenário.
- **Corte por custo e valor:** definir o tamanho da lista com o custo do contato e o valor de cada contratação, e checar a calibração das probabilidades.
- **Piloto com grupo de controle:** medir o ganho em vendas, não só na métrica.
- **No deploy:** validar categorias e faixas na entrada, devolver o motivo da nota (SHAP) e medir o tempo de resposta do endpoint.

---

## Referências

- Moro, S., Cortez, P. & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22–31.
- Saito, T. & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), e0118432.
- van den Goorbergh, R. et al. (2022). The harm of class imbalance corrections for risk prediction models. *Journal of the American Medical Informatics Association*, 29(9), 1525–1534.
- Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
- Lundberg, S. M. et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56–67.
- Cover, T. & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27.
