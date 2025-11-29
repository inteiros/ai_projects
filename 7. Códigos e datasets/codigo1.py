import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# 1) Carrega o CSV (ajustar o caminho)
df = pd.read_csv("/content/drive/MyDrive/7. Códigos e datasets/Crop_recommendation.csv")  # ajuste o caminho conforme necessário

# 2) Separa features e label
X = df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
y = df["label"]

# 3) Codifica as classes em números
le = LabelEncoder()
y_enc = le.fit_transform(y)


# 4) Divide em treino e teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.3, random_state=42, stratify=y_enc
)

# 5) Normaliza as features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6) Define e treina a MLP
mlp = MLPClassifier(
    hidden_layer_sizes=(10,),  # uma camada oculta com 10 neurônios
    activation='relu',
    solver='adam',
    learning_rate_init=0.001,
    max_iter=300,
    random_state=42,
    verbose=True
)
#Treina a MLP
mlp.fit(X_train_scaled, y_train)

#7) Plota curva de treinamento

plt.figure()
plt.plot(range(1, len(mlp.loss_curve_) + 1), mlp.loss_curve_)
plt.xlabel('Iteração')
plt.ylabel('Loss')
plt.title('Curva de Treinamento da MLP')
plt.grid(True)
plt.show()

# 8) Imprime a arquitetura da rede neural
print("Arquitetura da MLP:")
print(f"Número de camadas (incluindo entrada e saída): {mlp.n_layers_}")
print(f"Tamanhos das camadas: {mlp.hidden_layer_sizes} (oculta), entrada: {X_train.shape[1]}, saída: {mlp.n_outputs_}")


# 9) Avalia no conjunto de teste
y_pred = mlp.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"Acurácia no teste: {acc:.2f}")

print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

print("\nMatriz de Confusão:")
print(confusion_matrix(y_test, y_pred))

# 10) Exemplo de predição para novos dados
new_sample = [[90, 42, 43, 20.88, 82.00, 6.50, 202.93]]
new_scaled = scaler.transform(new_sample)
pred_class = le.inverse_transform(mlp.predict(new_scaled))
print("Cultura prevista:", pred_class[0])
