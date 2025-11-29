#Instalar o pycaret
#pip install pycaret


#Importar Bibliotecas
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

#Carregar a biblioteca
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

#Carrega a base de dados
df = pd.read_csv('breast_cancer.csv')

#Separar as features
X = df[["radius_mean","texture_mean","perimeter_mean","area_mean","smoothness_mean","compactness_mean","concavity_mean","concave points_mean","symmetry_mean","fractal_dimension_mean","radius_se","texture_se","perimeter_se","area_se","smoothness_se","compactness_se","concavity_se","concave points_se","symmetry_se","fractal_dimension_se","radius_worst","texture_worst","perimeter_worst","area_worst","smoothness_worst","compactness_worst","concavity_worst","concave points_worst","symmetry_worst","fractal_dimension_worst"]]
y = df["diagnosis"]

#Dividir conjunto de treino e treinamento
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

#Padronizar os dados
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#Criar um vetor para armazenar todas as acurácias
acuracias = {}

# Regressão Logística
print("\n=== Regressão Logística ===")
logreg = LogisticRegression(max_iter=200)
logreg.fit(X_train_scaled, y_train)
y_pred_logreg = logreg.predict(X_test_scaled)
acuracias["Logística"] = accuracy_score(y_test, y_pred_logreg)
print("Acurácia:", acuracias["Logística"])
print(classification_report(y_test, y_pred_logreg))

# k-NN
print("\n=== k-Nearest Neighbors ===")
knn = KNeighborsClassifier(n_neighbors=11)
knn.fit(X_train_scaled, y_train)
y_pred_knn = knn.predict(X_test_scaled)
acuracias["k-NN"] = accuracy_score(y_test, y_pred_knn)
print("Acurácia:", acuracias["k-NN"])
print(classification_report(y_test, y_pred_knn))

#SVM
print("\n=== Support Vector Machine ===")
svm = SVC(kernel="rbf", gamma="scale")
svm.fit(X_train_scaled, y_train)
y_pred_svm = svm.predict(X_test_scaled)
acuracias["SVM"] = accuracy_score(y_test, y_pred_svm)
print("Acurácia:", acuracias["SVM"])
print(classification_report(y_test, y_pred_svm))

#Árvore de Decisão
print("\n=== Árvore de Decisão ===")
tree = DecisionTreeClassifier(random_state=42)
tree.fit(X_train, y_train)
y_pred_tree = tree.predict(X_test)
acuracias["Árvore"] = accuracy_score(y_test, y_pred_tree)
print("Acurácia:", acuracias["Árvore"])
print(classification_report(y_test, y_pred_tree))

#Plotar um gráfico com a comparação dos resultados
plt.figure(figsize=(8, 5))
bars = plt.bar(acuracias.keys(), acuracias.values(), color='skyblue')
plt.title('Comparação de Acurácia dos Modelos')
plt.ylabel('Acurácia')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Escrever a acurácia em cima de cada barra
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.02, f"{yval:.2f}", ha='center', va='bottom')

plt.show()

#Aplciar o autoML
print("\n=== AutoML com PyCaret ===")
# --- CORREÇÃO AQUI ---
# Adicione 'ignore_features' para que o PyCaret não tente usar 'id' e 'Unnamed: 32'
exp = setup(
    data=df, # Passa o DataFrame completo
    target="diagnosis",
    ignore_features=['id', 'Unnamed: 32'], # Adiciona as colunas a serem ignoradas
    train_size=0.7,
    session_id=42,
    verbose=False,
)

best_model = compare_models()

# Junta X_test com y_test
X_test_with_target = X_test.copy()
X_test_with_target["diagnosis"] = y_test.values

# Avaliar no mesmo conjunto de teste original
preds = predict_model(best_model, data=X_test)
auto_acc = accuracy_score(y_test, preds["prediction_label"])  # Usando a coluna correta

best_name = type(best_model).__name__
acuracias[f"AutoML ({best_name})"] = auto_acc

print(f"Melhor modelo AutoML: {best_name} — Acurácia: {auto_acc:.3f}\n")





#Plotar um gráfico com a comparação dos resultados + o melhor do autoML
plt.figure(figsize=(10, 6))
colors = plt.cm.Blues_r(range(len(acuracias)))
bars = plt.bar(acuracias.keys(), acuracias.values(), color=colors)
plt.title("Comparação de Acurácia dos Modelos")
plt.ylabel("Acurácia")
plt.ylim(0, 1)
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.xticks(rotation=45, ha="right")

for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, height + 0.02, f"{height:.2f}", ha="center", va="bottom")

plt.tight_layout()
plt.show()

