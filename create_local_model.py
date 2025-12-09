# create_local_model.py
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import json

print("Création de modèles compatibles localement...")

# ====== 1. MODÈLE CNN SIMPLE ======
print("\n1. Création CNN simple (150x150)...")

simple_cnn = models.Sequential([
    layers.Input(shape=(150, 150, 3)),
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(3, activation='softmax')
])

simple_cnn.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Sauvegarder
simple_cnn.save('model/simple_cnn_local.h5')
print("✓ CNN simple sauvegardé: model/simple_cnn_local.h5")

# ====== 2. MODÈLE SIMPLE POUR TEST ======
print("\n2. Création modèle de test (224x224)...")

# Un modèle très simple pour remplacer MobileNetV2
test_model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dense(3, activation='softmax')
])

test_model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Sauvegarder
test_model.save('model/test_model_local.h5')
print("✓ Modèle test sauvegardé: model/test_model_local.h5")

# ====== 3. METTRE À JOUR LES CLASSES ======
print("\n3. Mise à jour des classes...")
class_names = ["rock", "paper", "scissors"]
with open('model/class_names.json', 'w') as f:
    json.dump(class_names, f)
print("✓ Classes sauvegardées")

print("\n" + "="*60)
print("MODÈLES CRÉÉS AVEC SUCCÈS!")
print("="*60)
print("\nUtilisez ces modèles dans votre application:")
print("1. simple_cnn_local.h5 - Pour les images 150x150")
print("2. test_model_local.h5 - Pour les images 224x224")
print("\nModifiez model_loader.py pour utiliser ces fichiers.")