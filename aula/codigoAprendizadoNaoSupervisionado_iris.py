#Importar Bibliotecas
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

#Carregar a biblioteca
df = pd.read_csv('IRIS.csv')
print(df.head())
print(df.columns)

#Selecionar os atributos para o modelo (todas as colunas numéricas)
atributos = ['sepal.length', 'sepal.width', 'petal.length', 'petal.width']
df_processado = df[atributos].copy()

#Econtrar o melhor valor de k usando o método do cotovelo
inertia = []
range_k = range(1, 11) # Testaremos de 1 a 10 clusters

for k in range_k:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(df_escalonado)
    inertia.append(kmeans.inertia_)

# Plotar o gráfico do cotovelo
plt.figure(figsize=(10, 6))
plt.plot(range_k, inertia, marker='o', linestyle='-')
plt.title('Método do Cotovelo para Determinar o Número Ideal de Clusters (k)')
plt.xlabel('Número de Clusters (k)')
plt.ylabel('Soma das Distâncias Quadradas Intra-Cluster (Inertia)')
plt.xticks(range_k)
plt.grid(True)
plt.show()

#Escolher o valor de k com base no gráfico do cotovelo.
n_clusters_ideal = 3

#Inicializar e treinar o modelo K-Means com o número ideal de clusters
kmeans_final = KMeans(n_clusters=n_clusters_ideal, random_state=42, n_init=10)
clusters_final = kmeans_final.fit_predict(df_escalonado)

#Adicionar a coluna de cluster ao DataFrame
df_processado['Cluster'] = clusters_final
df['Cluster'] = clusters_final # Adiciona os clusters ao DataFrame original do Iris

#Visualizar os clusters (usando as duas primeiras features para facilitar a visualização)
x_col = 'sepal.length'
y_col = 'sepal.width'
hue_col = 'Cluster'

plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x=x_col, y=y_col, hue=hue_col, palette='viridis')
plt.title(f'Clusters de Iris ({x_col} vs {y_col})')
plt.xlabel(x_col)
plt.ylabel(y_col)
plt.legend(title='Cluster')
plt.show()


