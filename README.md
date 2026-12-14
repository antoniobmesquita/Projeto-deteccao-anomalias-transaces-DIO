# 💳 Detecção de Fraudes em Transações com Cartão de Crédito

Projeto desenvolvido como desafio da [DIO](https://www.dio.me/) que aplica técnicas de Machine Learning para identificar transações fraudulentas em um conjunto de dados altamente desbalanceado.

O notebook percorre o fluxo completo de um projeto de classificação: exploração dos dados, pré-processamento, treino e comparação de modelos, ajuste de hiperparâmetros e explicabilidade.

## 🎯 Objetivo

Construir e comparar modelos capazes de detectar fraudes em transações de cartão de crédito, priorizando métricas adequadas a dados desbalanceados (recall, precisão, AUC e curva Precision-Recall) em vez de apenas acurácia.

## 📊 Dataset

- **Fonte:** [Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Tamanho:** 284.807 transações e 31 colunas
- **Variáveis:**
  - `Time`: segundos decorridos desde a primeira transação
  - `V1` a `V28`: componentes principais (PCA) das variáveis originais, anonimizadas por confidencialidade
  - `Amount`: valor da transação
  - `Class`: variável alvo (`0` = normal, `1` = fraude)
- **Desbalanceamento:** apenas **~0,17%** das transações são fraudes (99,83% são normais)

> O arquivo `creditcard.csv` não está incluído neste repositório. Baixe-o pelo link acima.

## 🔄 Etapas do projeto

1. **Leitura e exploração:** `info()`, `shape` e distribuição da variável alvo
2. **Pré-processamento:**
   - Transformação logarítmica do valor (`Amount_log`, via `log1p`)
   - Padronização do valor (`Amount_scaled`, via `StandardScaler`)
3. **Divisão treino/teste:** 70/30, estratificada pela classe (`random_state=42`)
4. **Modelagem e avaliação:**
   - Regressão Logística
   - Random Forest (`class_weight="balanced"`)
   - XGBoost (`scale_pos_weight=10`)
5. **Técnicas para dados desbalanceados:** exemplos de *undersampling* e *oversampling* (SMOTE)
6. **Pipelines e ajuste de threshold:** teste de um limiar de decisão de 0,3
7. **Importância das variáveis** (XGBoost)
8. **Ajuste de hiperparâmetros** com `GridSearchCV` (5 folds, métrica ROC AUC)
9. **Explicabilidade** com SHAP

## 📈 Resultados

Métricas na classe de fraude (`Class = 1`) no conjunto de teste (85.443 transações, 148 fraudes):

| Modelo | Precisão | Recall | F1-score | AUC |
|---|---|---|---|---|
| Regressão Logística | 0,87 | 0,66 | 0,75 | 0,930 |
| Random Forest | 0,84 | 0,76 | 0,79 | 0,962 |
| **XGBoost** | **0,94** | **0,78** | **0,85** | **0,969** |

**Efeito do threshold (0,3 em vez de 0,5):**

| Modelo | Precisão | Recall | F1-score |
|---|---|---|---|
| Regressão Logística | 0,85 | 0,71 | 0,77 |
| Random Forest | 0,59 | 0,80 | 0,68 |

Baixar o limiar aumenta o recall, mas custa precisão, ou seja, mais alarmes falsos. A escolha ideal depende do custo de uma fraude não detectada versus o de bloquear uma transação legítima.

**Melhores hiperparâmetros do XGBoost (GridSearchCV):** `max_depth=7`, `n_estimators=50`.

O **XGBoost** apresentou o melhor desempenho geral entre os modelos testados.

## 🛠️ Tecnologias

- Python 3
- pandas e NumPy
- scikit-learn
- imbalanced-learn (SMOTE)
- XGBoost
- SHAP
- Matplotlib
- Google Colab

## 🔧 Possíveis melhorias

- Usar as versões de `Amount` transformadas (`Amount_log`/`Amount_scaled`) no lugar da original, em vez de mantê-las juntas
- Aplicar SMOTE e undersampling **apenas no conjunto de treino** e treinar modelos com eles, comparando com as abordagens por pesos de classe
- Escolher o threshold de forma sistemática (ex.: pela curva Precision-Recall ou por custo de negócio)
- Treinar o XGBoost final com os melhores hiperparâmetros encontrados no `GridSearchCV`
- Testar validação cruzada estratificada e outros modelos (LightGBM, por exemplo)

## 📄 Licença

Defina aqui a licença do seu projeto (ex.: MIT).

## 👤 Autor

**Antônio Bazílio de Mesquita Neto**
[LinkedIn](https://www.linkedin.com/in/antonio-bazilio-de-mesquita-neto/) · [GitHub](https://github.com/antoniobmesquita)
