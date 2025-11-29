"""Código VGG16.ipynb"""

from google.colab import drive
drive.mount('/content/drive')

"""**1. Importar Bibliotecas**"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score,recall_score, f1_score
import matplotlib.pyplot as plt

"""**2. Definir o caminho das pastas**"""

train_dir = '/content/drive/MyDrive/8. Base de Dados e Codigos/train'
test_dir = '/content/drive/MyDrive/8. Base de Dados e Codigos/test'

"""**3. Definindo o tamanho que eu quero trabalhar com as imagen, o batch size o número de classes**"""

img_height, img_width = 224, 224
batch_size = 32
num_classes = 4

"""**4. Carregue os dados do conjunto de teste e treinamento**

"""

train_datagen = ImageDataGenerator(rescale=1./255)
test_datagen  = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical'
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

"""**5. Carregar a arquitetura da CNN**"""

# Carregando a VGG16 pré-treinada
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(img_height, img_width, 3))

# Congela os pesos da VGG16
base_model.trainable = False

# Cria o modelo completo com suas camadas densas
model = models.Sequential([
    base_model,
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(4, activation='softmax')  # 4 é o número de classes
])
base_model.summary()
model.summary()

"""**6. Compilar o Modelo**"""

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

"""**7. Realizar o treinamento por 10 epocas**"""

# Treinamento
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=test_generator
)

"""**8. Realizar o treinamento por mais 5 epocas**"""

history_finetune = model.fit(
    train_generator,
    epochs=15,  # 10 já treinadas + 5 novas
    initial_epoch=10,  # Começa da época 10
    validation_data=test_generator
)

"""**9. Avaliação no conjunto de teste**"""

y_true = test_generator.classes

y_pred_prob = model.predict(test_generator, verbose=0)
y_pred      = np.argmax(y_pred_prob, axis=1)

acc  = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
rec  = recall_score(y_true, y_pred, average='macro', zero_division=0)
f1   = f1_score(y_true, y_pred, average='macro', zero_division=0)

print('\n===== MÉTRICAS =====')
print(f'Acurácia : {acc:.4f}')
print(f'Precisão : {prec:.4f}')
print(f'Recall   : {rec:.4f}')
print(f'F1-score : {f1:.4f}\n')

# Relatório detalhado por classe (opcional)
print(classification_report(y_true, y_pred,
                            target_names=list(test_generator.class_indices.keys()),
                            zero_division=0))

# Matriz de confusão
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation='nearest')
plt.title('Matriz de Confusão')
plt.colorbar()
tick_marks = np.arange(num_classes)
plt.xticks(tick_marks, test_generator.class_indices.keys(), rotation=45)
plt.yticks(tick_marks, test_generator.class_indices.keys())
plt.xlabel('Previsto')
plt.ylabel('Real')
plt.tight_layout()
plt.show()