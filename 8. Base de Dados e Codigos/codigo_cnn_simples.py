"""Codigo CNN Simples.ipynb"""

from google.colab import drive
drive.mount('/content/drive')

"""**1. Importar Bibliotecas**"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score,recall_score, f1_score
import matplotlib.pyplot as plt

"""**2. Definir o caminho das pastas**"""

train_dir = '/content/drive/MyDrive/8. Base de Dados e Codigos/train'
test_dir = '/content/drive/MyDrive/8. Base de Dados e Codigos/test'

"""**3. Definindo o tamanho que eu quero trabalhar com as imagen, o batch size o número de classes**"""

img_height, img_width = 128, 128
batch_size = 32
num_classes = 4

"""**4. Carregue os dados do conjunto de teste e treinamento**"""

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
    # shuffle=True (padrão), as imagens são embaralhadas aleatoriamente antes de serem entregues ao modelo, a cada época.
    #Isso é bom para o treinamento, pois ajuda a rede a não memorizar a ordem dos dados.
)

"""**5. Crie o a arquitetura/topologia da CNN**"""

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(img_height, img_width, 3)),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

"""**6. Realize o treinamento**"""

history = model.fit(
    train_generator,
    epochs=10,
    validation_data = test_generator
)

"""**7. Salvar os pesos obtidos no treinamento**"""

weights_file = '/content/drive/MyDrive/8. Base de Dados e Codigos/cnn1.weights.h5'
model.save_weights(weights_file)
print(f'Pesos salvos em: {weights_file}')

"""**8. Carregar os pesos da CNN**"""

def build_model(input_shape=(128, 128, 3), num_classes=4):
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        tf.keras.layers.MaxPooling2D(2, 2),

        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),

        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    return model

model_loaded = build_model()
model_loaded.compile(optimizer='adam',
                    loss='categorical_crossentropy',
                    metrics=['accuracy'])
model_loaded.load_weights(weights_file)
print('Pesos carregados no novo modelo.')

"""**9. Avaliação no conjunto de teste**"""

y_true = test_generator.classes

y_pred_prob = model_loaded.predict(test_generator, verbose=0)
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

"""**10. Mostra a curva de loss durante o treinamento**"""

plt.figure()
plt.plot(history.history['loss'], label='Treino')
plt.title('Loss por Época')
plt.ylabel('Loss')
plt.xlabel('Época')
plt.legend()
plt.show()

"""**11. Classifica apenas uma imagem**"""

sample_path = '/content/drive/MyDrive/8. Base de Dados e Codigos/test/healthy/01c3bf88-d315-42a3-8fa1-fc80a05c97f1___R.S_HL 8189 copy.jpg'
img = load_img(sample_path, target_size=(img_height, img_width))
img_array = img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

pred_prob = model_loaded.predict(img_array)
pred_idx  = np.argmax(pred_prob, axis=1)[0]
class_labels = list(train_generator.class_indices.keys())
print(f'A imagem {os.path.basename(sample_path)} foi classificada como: {class_labels[pred_idx]}')

# (Opcional) visualizar a imagem
plt.figure()
plt.imshow(load_img(sample_path))
plt.title(f'Previsto: {class_labels[pred_idx]}')
plt.axis('off')
plt.show()

"""**12. Treinando o modelo por mais 5 epocas.**"""

model_loaded = build_model()
model_loaded.compile(optimizer='adam',
                     loss='categorical_crossentropy',
                     metrics=['accuracy'])
model_loaded.load_weights('/content/drive/MyDrive/8. Base de Dados e Codigos/cnn1.weights.h5')

history_continued = model_loaded.fit(
    train_generator,
    initial_epoch=10,       # Começa da época 10
    epochs=15,              # Vai até a época 15
    validation_data=test_generator
)

"""**13. Salvar os pesos do novo treinamento**"""

weights_file2 = '/content/drive/MyDrive/8. Base de Dados e Codigos/cnn1_15.weights.h5'
model.save_weights(weights_file)
print(f'Pesos salvos em: {weights_file2}')

"""**14. Carregar os novos pessos**"""

def build_model(input_shape=(128, 128, 3), num_classes=4):
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        tf.keras.layers.MaxPooling2D(2, 2),

        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),

        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    return model

model_loaded = build_model()
model_loaded.compile(optimizer='adam',
                     loss='categorical_crossentropy',
                     metrics=['accuracy'])
model_loaded.load_weights(weights_file)
print('Pesos carregados no novo modelo.')

"""**15. Avaliação no conjunto de teste**"""

y_true = test_generator.classes

y_pred_prob = model_loaded.predict(test_generator, verbose=0)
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