# ==============================================================================
# Bloco 1: Configuração Inicial e Visualização (Conforme seu código)
# ==============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv("salarydata.csv")
df.head(5)

plt.figure(figsize=(10,6))
plt.scatter(df["YearsExperience"], df["Salary"], marker="x", color="orange")
plt.xlabel("Anos de Experiência")
plt.ylabel("Salário")
plt.title("Anos de Experiência x Salário")
plt.grid(True, linestyle="--", alpha=0.4)
plt.show()

#

print("DataFrame carregado:")
print(df.head())
print("-" * 30)

# ==============================================================================
# Bloco 2: Implementação da Regressão Linear com Scikit-learn
# ==============================================================================
print("\n--- Bloco 2: Implementação da Regressão Linear ---")

# ------------------------------------------------------------------------------
# 2.1 Preparando os Dados para o Modelo (Features X e Alvo y)
# ------------------------------------------------------------------------------
print("\n--- 2.1 Preparando Features (X) e Alvo (y) ---")
# X: Variável(is) independente(s) - 'YearsExperience'
# y: Variável dependente (o que queremos prever) - 'Salary'

X = df[['YearsExperience']]  # DataFrame 2D para as features
y = df['Salary']   # Series 1D para o alvo

print("Formato de X:", X.shape)
# print(X.head())
print("Formato de y:", y.shape)
# print(y.head())

# ------------------------------------------------------------------------------
# 2.2 Dividindo em Dados de Treino e Teste
# ------------------------------------------------------------------------------
print("\n--- 2.2 Dividindo em Dados de Treino e Teste ---")
# test_size=0.2 significa 20% para teste, 80% para treino
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

print(f"Tamanho de X_train: {X_train.shape}, X_test: {X_test.shape}")
print(f"Tamanho de y_train: {y_train.shape}, y_test: {y_test.shape}")

# ------------------------------------------------------------------------------
# 2.3 Criando e Treinando o Modelo de Regressão Linear
# ------------------------------------------------------------------------------
print("\n--- 2.3 Criando e Treinando o Modelo ---")
# 1. Instanciar o modelo
modelo_regressao = LinearRegression()

# 2. Treinar o modelo (encontrar a melhor reta) usando os dados de treino
modelo_regressao.fit(X_train, y_train)

print("Modelo treinado!")

# ------------------------------------------------------------------------------
# 2.4 Fazendo Predições com o Modelo Treinado
# ------------------------------------------------------------------------------
print("\n--- 2.4 Fazendo Predições ---")
# Usar o modelo treinado para prever os 'Salary' para o conjunto de teste (X_test)
y_predicoes = modelo_regressao.predict(X_test)

# Comparar valores reais (y_test) com os preditos (y_predicoes)
df_resultados = pd.DataFrame({'Anos_de_Experiência': X_test['YearsExperience'],
                              'Salário': y_test,
                              'Salário_Predito': y_predicoes.round(2)})
print("Resultados das Predições (Conjunto de Teste):")
print(df_resultados)

print("\n--- Fim do Bloco 2 ---")

# ==============================================================================
# (O Bloco 3 - Visualização da Reta e Interpretação dos Coeficientes)
# ==============================================================================

print("\n--- Visualizando a Reta de Regressão (Parte do Bloco 3) ---")
plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, color='blue', label='Dados de Teste Reais', marker='o')
plt.scatter(X_train, y_train, color='grey', label='Dados de Treino', marker='x', alpha=0.7) # Opcional: mostrar dados de treino
plt.plot(X_test, y_predicoes, color='red', linewidth=2, label='Linha de Regressão (Modelo)')
plt.xlabel("Anos de Experiência")
plt.ylabel("Salário")
plt.title("Regressão Linear: Anos de Experiência x Salário")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.show()

#

coef_angular = modelo_regressao.coef_[0]
coef_linear = modelo_regressao.intercept_
print(f"\nCoeficiente Angular (Inclinação da reta 'a'): {coef_angular:.2f}")
print(f"Coeficiente Linear (Intercepto 'b'): {coef_linear:.2f}")
print(f"Equação da reta: Salário_Predito = {coef_angular:.2f} * Anos_de_Experiência + {coef_linear:.2f}")

#

from sklearn.metrics import mean_absolute_error

#"Em média, as previsões de nota do nosso modelo estão erradas em X pontos, para mais ou para menos, em relação às notas reais dos alunos."
mae = mean_absolute_error(y_test, y_predicoes)
print(f"Erro Absoluto Médio (MAE): {mae:.2f}")