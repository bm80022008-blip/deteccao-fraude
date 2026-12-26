# Deteccao-fraude
Detecção de fraude em cartão de crédito com Machine Learning, comparando Regressão Logística, Random Forest e XGBoost.

## 1. O problema e o desbalanceamento

- Detectar fraudes em transações reais de cartão de crédito, sendo: 0 = compra normal e 1 = fraude.
- O desbalanceamento do dataset (0 = 99.8%; 1 = 0.17%) tende a ser um grande problema, porque o modelo pode aprender errado. Respondendo "não é fraude", ele vai acertar 99.8% das vezes, mas esse modelo nunca detecta fraude. Por isso avaliamos Precision, Recall e F1 da classe 1 (fraude).

## 2. Preparação dos dados

- Para ajudar na análise e no desempenho do nosso modelo, na preparação de dados, criamos a variável `Amount_log` com a função `np.log1p` (aplica uma transformação logarítmica nos valores da coluna `Amount`), ajudando o modelo a identificar padrões com mais facilidade.
- Preparamos os dados para treinar o modelo separando em `X` e `Y`. `X` representando as features (variáveis de entrada) e `Y` o target (o que desejamos ver). Utilizamos a técnica `train_test_split` para dividir os dados em conjunto de treino e teste, sendo 30% dos dados para teste e 70% dos dados para treino, `random_state=42` para garantir que a divisão seja sempre a mesma e `stratify=y` garante que a proporção de fraudes e não fraudes seja mantida.
- Transformamos os dados com `StandardScaler` para que tenham média igual a 0 e desvio padrão igual a 1 - `fit_transform` no `x_train` e `transform` no `x_test`.
  
## 3. Comparação entre os modelos

- Para comparação, aplicamos os modelos: Logistic Regression, Random Forest e XGBoost pelo fato de a Accuracy poder ser alta mesmo sem detectar fraudes. No `classification_report` reproduzi 3 tabelas para ver as métricas mais importantes para a nossa avaliação. No "Logistic Regression" tivemos uma boa precisão de 86%, no entanto, deixando passar 38% das fraudes reais, com 0.62 de recall e 0.72 de F1-score. O recall no "Random Forest" foi de 0.62 para 0.76, pegando mais fraudes, perdendo 2 pontos de precisão (84%) e elevando o F1-score para 0.80. O "XGBoost" teve os melhores resultados, sendo 0.94 de precisão, 0.78 de recall e 0.85 de F1-score.

- Na ROC CURVE e no Precision and Recall Curve empreguei também os três modelos mencionados acima, tendo como resultado no ROC CURVE: `AUC_LR`: 0.9566; `AUC_RF`: 0.9683; `AUC_XGB`: 0.9687. E no Precision and Recall Curve: XGBoost (verde) foi o que ficou mais perto do canto superior direito, liderando em praticamente toda a região útil do gráfico; Random Forest (laranja) ficou bem à frente da Logistic Regression, passando um pouco da linha verde após a precisão cair para menos de 0.20; Logistic Regression (azul) ficou mais abaixo e mais à esquerda.   

## 4. Limiar de decisão e SHAP

- O limiar escolhido foi de 0.3: se a probabilidade for maior, consideramos como fraude. Dessa forma, queremos detectar mais fraudes, mesmo que isso gere mais falsos positivos. Os resultados foram: Logistic Regression:
P 0.80 / R 0.66 / F1 0.72; Random Forest: P 0.65 / R 0.82 / F1 0.73; XGBoost: P 0.91 / R 0.79 / F1 0.84.
- O SHAP nas 100 primeiras amostras do conjunto de teste mostrou que as variáveis que mais contribuíram para a decisão do modelo foram `V4` (+1.6) e `V14` (+1.43).

## 5. O que mudei em relação à Expert

- Fiz a aplicação do `StandardScaler` depois da divisão do `train_test_split`, ajustando também o `fit_transform` só no treino (`x_train`) e `transform` no teste (`x_test`).
- Usei os 3 modelos (Logistic Regression, Random Forest e o XGBoost), criando uma variável própria para cada um e, no `classification_report`, imprimi 3 tabelas para visualizar o resultado delas, reutilizando essas mesmas variáveis na ROC CURVE, Precision and Recall Curve e no resultado do threshold escolhido.
- No gráfico da importância das variáveis, em vez de números, usei o nome das variáveis (`V1`, `V2`, `V3`...) e, para a visualização, utilizei o `barh` (gráfico de barras deitadas).
