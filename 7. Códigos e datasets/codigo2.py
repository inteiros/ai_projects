import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# 1) Carrega o CSV (ajustar o caminho)
df = pd.read_csv("/content/drive/MyDrive/Aula DeepLearning/winequality-white.csv", sep=';')  # ajuste o caminho conforme necessário

# 2) Separa features e label
X = df.drop('quality', axis=1)
y = df['quality']

# 3. Normalizar os dados
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Cria os conjuntos de teste e treinamento
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 5. Criar o MLPRegressor
mlp = MLPRegressor(hidden_layer_sizes=(64, 32), activation='relu',
                   solver='adam', max_iter=400, random_state=42,
                   verbose=True)  # <-- ativa logs do treinamento

# 6. Treinar o modelo
mlp.fit(X_train, y_train)

# 7. Fazer previsões
y_pred = mlp.predict(X_test)

# 8. Avaliar o modelo
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.2f}")
print(f"MSE: {mse:.2f}")
print(f"R2 Score: {r2:.2f}")

# 9. Mostrar algumas previsões
for true_val, pred_val in zip(y_test[:5], y_pred[:5]):
    print(f"Real: {true_val}, Previsto: {pred_val:.2f}")

# 10. Plotar a curva de perda
plt.figure(figsize=(10, 6))
plt.plot(mlp.loss_curve_)
plt.title('Curva de perda durante o treinamento')
plt.xlabel('Épocas')
plt.ylabel('Loss')
plt.grid(True)
plt.show()

# 11. Plotar gráfico de barras comparando Real vs Previsto
N = 20  # número de amostras para plotar
indices = range(N)

plt.figure(figsize=(12, 6))
plt.bar(indices, y_test[:N], width=0.4, label='Real', align='center')
plt.bar([i + 0.4 for i in indices], y_pred[:N], width=0.4, label='Previsto', align='center')

plt.xlabel('Amostras')
plt.ylabel('Qualidade do Vinho')
plt.title('Comparação entre Valores Reais e Previsto (Primeiras 20 Amostras)')
plt.xticks([i + 0.2 for i in indices], indices)
plt.legend()
plt.show()
