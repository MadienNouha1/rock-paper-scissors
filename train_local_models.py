# train_local_models.py - Entraîner localement sur quelques images
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
from PIL import Image
import json

print("Entraînement des modèles locaux...")

# 1. CRÉER DES DONNÉES D'ENTRAÎNEMENT SIMULÉES
print("\n1. Création de données d'entraînement...")

# Créer un petit dataset (20 images par classe)
def create_training_data():
    images = []
    labels = []
    
    # Taille des images
    img_size = (150, 150)
    
    for class_idx, class_name in enumerate(['rock', 'paper', 'scissors']):
        for i in range(20):  # 20 images par classe
            # Créer une image aléatoire avec une "signature" pour la classe
            img = np.random.randn(*img_size, 3) * 50 + 128
            
            # Ajouter un motif spécifique à chaque classe
            if class_name == 'rock':
                # Forme ronde pour "rock"
                center = (75, 75)
                y, x = np.ogrid[:150, :150]
                mask = (x - center[0])**2 + (y - center[1])**2 <= 40**2
                img[mask] = [200, 100, 50]  # Couleur marron
                
            elif class_name == 'paper':
                # Rectangle pour "paper"
                img[40:110, 40:110] = [240, 240, 240]  # Blanc cassé
                
            else:  # scissors
                # Forme en X pour "scissors"
                for j in range(150):
                    img[j, j] = [100, 100, 200]  # Diagonale bleue
                    img[j, 149-j] = [100, 100, 200]  # Anti-diagonale
            
            # Normaliser et ajouter
            img = np.clip(img, 0, 255).astype(np.uint8)
            images.append(img)
            labels.append(class_idx)
    
    return np.array(images), np.array(labels)

X_train, y_train = create_training_data()
print(f"✓ Données créées: {X_train.shape[0]} images, {X_train.shape[1:]} pixels")

# 2. CRÉER ET ENTRÂINER LE CNN SIMPLE
print("\n2. Entraînement du CNN Simple...")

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

# Entraînement rapide
history = simple_cnn.fit(
    X_train / 255.0,  # Normaliser
    y_train,
    epochs=10,
    batch_size=8,
    validation_split=0.2,
    verbose=1
)

# Sauvegarder
simple_cnn.save('model/simple_cnn_trained_local.h5')
print(f"✓ CNN Simple entraîné et sauvegardé")
print(f"  Accuracy finale: {history.history['accuracy'][-1]:.2%}")

# 3. CRÉER ET ENTRÂINER UN MODÈLE POUR 224x224
print("\n3. Création du modèle 224x224...")

# Modèle pour remplacer MobileNetV2
mobile_model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.Dense(3, activation='softmax')
])

mobile_model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Redimensionner les images pour l'entraînement
X_train_224 = np.array([np.array(Image.fromarray(img).resize((224, 224))) 
                        for img in X_train])

# Entraînement
history_mobile = mobile_model.fit(
    X_train_224 / 255.0,
    y_train,
    epochs=8,
    batch_size=8,
    validation_split=0.2,
    verbose=1
)

mobile_model.save('model/mobile_net_trained_local.h5')
print(f"✓ Modèle 224x224 entraîné et sauvegardé")
print(f"  Accuracy finale: {history_mobile.history['accuracy'][-1]:.2%}")

# 4. METTRE À JOUR LES FICHIERS
print("\n4. Mise à jour des fichiers...")

# Mettre à jour class_names.json
class_names = ["rock", "paper", "scissors"]
with open('model/class_names.json', 'w') as f:
    json.dump(class_names, f)

print("✓ Fichiers mis à jour")

# 5. TESTER LES MODÈLES
print("\n5. Test des modèles...")

# Test avec une image exemple
test_img = X_train[0:1] / 255.0  # Première image
test_img_224 = X_train_224[0:1] / 255.0

pred_cnn = simple_cnn.predict(test_img, verbose=0)
pred_mobile = mobile_model.predict(test_img_224, verbose=0)

print(f"\nRésultats du test:")
print(f"CNN Simple - Prédiction: {class_names[np.argmax(pred_cnn)]} "
      f"({np.max(pred_cnn)*100:.1f}%)")
print(f"Mobile Model - Prédiction: {class_names[np.argmax(pred_mobile)]} "
      f"({np.max(pred_mobile)*100:.1f}%)")

print("\n" + "="*60)
print("✅ MODÈLES LOCAUX ENTRÂINÉS AVEC SUCCÈS!")
print("="*60)
print("\nPour utiliser ces modèles, modifiez model_loader.py pour charger:")
print("  • simple_cnn_trained_local.h5")
print("  • mobile_net_trained_local.h5")