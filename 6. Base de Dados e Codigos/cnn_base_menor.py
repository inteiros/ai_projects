from google.colab import drive
drive.mount('/content/drive')

"""**1. Importar Bibliotecas**"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score
import matplotlib.pyplot as plt
from sklearn.utils import class_weight
import math

"""**2. Definir o caminho das pastas**"""

# Diretórios
train_dir = '/content/drive/MyDrive/6. Base de Dados e Codigos/train'
val_dir = '/content/drive/MyDrive/6. Base de Dados e Codigos/val'
test_dir = '/content/drive/MyDrive/6. Base de Dados e Codigos/test'

"""**3. Definindo o tamanho que eu quero trabalhar com as imagen, o batch size o número de classes**"""

# Parâmetros
img_height, img_width = 128, 128
batch_size = 32
num_classes = 4

"""**4. Carregue os dados do conjunto de teste e treinamento**"""

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,       # Gira a imagem em até 20 graus
    width_shift_range=0.2,   # Desloca a imagem horizontalmente em até 20%
    height_shift_range=0.2,  # Desloca a imagem verticalmente em até 20%
    shear_range=0.2,         # Aplica cisalhamento
    zoom_range=0.2,          # Aplica zoom
    horizontal_flip=True,    # Vira a imagem horizontalmente
    fill_mode='nearest'      # Preenche pixels recém-criados usando a estratégia nearest
)

# Apenas reescala para validação e teste (sem augmentation)
validation_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

# Geradores de dados para treinamento, validação e teste
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical'
)

validation_generator = validation_datagen.flow_from_directory(
    val_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False # Não embaralhar para garantir que as classes sejam contadas corretamente para class_weight
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False # Importante para avaliar métricas corretamente
)

"""**5. Calcular o peso da classes**"""

class_counts = {}
for class_name in os.listdir(train_dir):
    class_path = os.path.join(train_dir, class_name)
    if os.path.isdir(class_path):
        class_counts[class_name] = len(os.listdir(class_path))

total_samples = sum(class_counts.values())
class_weights = {}
for i, class_name in enumerate(sorted(train_generator.class_indices.keys())):
    class_index = train_generator.class_indices[class_name]
    # Fórmula comum para class_weight: total_samples / (num_classes * class_count_for_this_class)
    class_weights[class_index] = total_samples / (num_classes * class_counts[class_name])

print(f"Pesos de Classe Calculados: {class_weights}")

@tf.function
def weighted_categorical_crossentropy(y_true, y_pred):
    # Calcula o crossentropy
    ce = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
    # Pega os pesos por classe
    weights = tf.reduce_sum(class_weights_tensor * y_true, axis=1)
    return tf.reduce_mean(ce * weights)

"""**5. Crie o a arquitetura/topologia da CNN**"""

from tensorflow.keras import models, layers, optimizers, callbacks
import math

# Define o modelo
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

# Define o otimizador Adam com taxa de aprendizado inicial
initial_lr = 0.001
adam = optimizers.Adam(learning_rate=initial_lr)

# Compila o modelo
model.compile(optimizer=adam,
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Mostra o resumo do modelo
model.summary()

# Define uma função de agendamento para o learning rate (exponencial)
def scheduler(epoch, lr):
    decay_rate = 0.1
    decay_step = 10
    if epoch % decay_step == 0 and epoch != 0:
        return lr * decay_rate
    return lr

# Cria o callback do scheduler
lr_scheduler = callbacks.LearningRateScheduler(scheduler)

"""**6. Realize o treinamento**"""

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,  # Parar se ficar 5 épocas sem melhorar o val_loss
    restore_best_weights=True #Salva os melhores pesos
)

# Treinamento do modelo
print("\nIniciando treinamento do modelo...")
history = model.fit(
    train_generator,
    epochs=50,
    callbacks=[early_stop, lr_scheduler],  # <-- ambos os callbacks aqui
    validation_data=validation_generator,
    class_weight=class_weights,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    validation_steps=validation_generator.samples // validation_generator.batch_size
)

"""**7. Salvar os pesos obtidos no treinamento**"""

weights_file = '/content/drive/MyDrive/6. Base de Dados e Codigos/cnn.weights.h5'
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

test_generator.reset() # Resetar o gerador para garantir que comece do início
y_pred_prob = model_loaded.predict(test_generator, steps=test_generator.samples // test_generator.batch_size + (1 if test_generator.samples % test_generator.batch_size else 0), verbose=1)
y_pred = np.argmax(y_pred_prob, axis=1)

# As classes verdadeiras para o conjunto de teste
y_true = test_generator.classes

# Ajustar y_true e y_pred se as quantidades de previsões e verdadeiras não corresponderem
# Isso pode acontecer se steps não for calculado exatamente, ou se o último batch não for completo
if len(y_pred) != len(y_true):
    print(f"Aviso: Número de previsões ({len(y_pred)}) não corresponde ao número de rótulos verdadeiros ({len(y_true)}). Ajustando...")
    y_true = y_true[:len(y_pred)]


# Calcular Métricas
acc = accuracy_score(y_true, y_pred)
balanced_acc = balanced_accuracy_score(y_true, y_pred) # Acurácia Balanceada
prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

print('\n===== MÉTRICAS DE TESTE =====')
print(f'Acurácia Normal      : {acc:.4f}')
print(f'Acurácia Balanceada  : {balanced_acc:.4f}')
print(f'Precisão (macro)     : {prec:.4f}')
print(f'Recall (macro)       : {rec:.4f}')
print(f'F1-score (macro)     : {f1:.4f}\n')

# Relatório detalhado por classe
print(classification_report(y_true, y_pred,
                            target_names=list(test_generator.class_indices.keys()),
                            zero_division=0))

# Matriz de confusão
cm = confusion_matrix(y_true, y_pred)
print('\nMatriz de Confusão:\n', cm)

"""**10. Mostra a curva de loss durante o treinamento**"""

# --- 6. Plotar Gráfico de Loss (Treino e Validação) ---
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Loss de Treinamento')
plt.plot(history.history['val_loss'], label='Loss de Validação')
plt.title('Loss durante o Treinamento e Validação')
plt.xlabel('Épocas')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()