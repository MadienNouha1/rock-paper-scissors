"""
Module de prédiction d'images avec gestion sécurisée des fichiers
Version corrigée pour la sérialisation JSON
"""

import numpy as np
from PIL import Image

# ============================================================================
# IMPORT DE PREPROCESS_INPUT AVEC FALLBACK
# ============================================================================

try:
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    PREPROCESS_SOURCE = "tensorflow.keras"
except ImportError:
    try:
        from keras.applications.mobilenet_v2 import preprocess_input
        PREPROCESS_SOURCE = "keras"
    except ImportError:
        print("⚠ preprocess_input non disponible - utilisation d'une version manuelle")
        
        # Version manuelle de preprocess_input pour MobileNetV2
        def preprocess_input(x):
            """
            Préprocessing manuel pour MobileNetV2
            Convertit les pixels de [0, 255] à [-1, 1]
            """
            x = x.astype('float32')
            # Normalisation MobileNetV2
            x /= 127.5
            x -= 1.0
            return x
        
        PREPROCESS_SOURCE = "manuel"

print(f"✓ preprocess_input importé depuis: {PREPROCESS_SOURCE}")

# ============================================================================
# FONCTIONS DE PRÉTRAITEMENT
# ============================================================================

def preprocess_for_simple_cnn(image_array, target_size=(150, 150)):
    """
    Prétraitement pour le modèle CNN Simple
    Redimensionne à 150x150 et normalise entre 0 et 1
    """
    # Redimensionner
    img = Image.fromarray(image_array).resize(target_size)
    img_array = np.array(img)
    
    # Normaliser [0, 1]
    img_array = img_array.astype('float32') / 255.0
    
    # Ajouter dimension batch (1, 150, 150, 3)
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

def preprocess_for_mobilenet(image_array, target_size=(224, 224)):
    """
    Prétraitement pour MobileNetV2
    Redimensionne à 224x224 et applique le préprocessing spécifique
    """
    # Redimensionner
    img = Image.fromarray(image_array).resize(target_size)
    img_array = np.array(img)
    
    # Préprocessing spécifique à MobileNetV2 (convertit à [-1, 1])
    img_array = preprocess_input(img_array)
    
    # Ajouter dimension batch (1, 224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

# ============================================================================
# FONCTION PRINCIPALE DE PRÉDICTION - VERSION CORRIGÉE JSON
# ============================================================================

def predict_image(image_path, model, model_type, class_names):
    """
    Fait une prédiction sur une image
    
    Args:
        image_path (str): Chemin vers l'image
        model: Modèle TensorFlow/Keras
        model_type (str): 'simple_cnn' ou 'mobile_net'
        class_names (list): Liste des noms de classes
    
    Returns:
        dict: Résultats de la prédiction (JSON serializable)
    """
    
    print(f"\n🔍 Analyse avec le modèle: {model_type}")
    
    # ============================================================
    # 1. CHARGEMENT SÉCURISÉ DE L'IMAGE
    # ============================================================
    try:
        # Utilisation d'un contexte 'with' pour garantir la fermeture
        with Image.open(image_path) as img:
            original_size = img.size
            print(f"  📷 Image chargée: {original_size[0]}x{original_size[1]} pixels")
            
            # Convertir en RGB (au cas où c'est en niveaux de gris)
            img = img.convert('RGB')
            img_array = np.array(img)
            
    except Exception as e:
        raise ValueError(f"❌ Impossible d'ouvrir l'image: {e}")
    
    # ============================================================
    # 2. PRÉTRAITEMENT SELON LE MODÈLE
    # ============================================================
    try:
        if model_type == 'simple_cnn':
            print(f"  ⚙️ Prétraitement CNN Simple (150x150)")
            processed_img = preprocess_for_simple_cnn(img_array, target_size=(150, 150))
        elif model_type == 'mobile_net':
            print(f"  ⚙️ Prétraitement MobileNetV2 (224x224)")
            processed_img = preprocess_for_mobilenet(img_array, target_size=(224, 224))
        else:
            raise ValueError(f"Type de modèle inconnu: {model_type}")
        
        print(f"  📐 Forme après prétraitement: {processed_img.shape}")
        
    except Exception as e:
        raise ValueError(f"❌ Erreur lors du prétraitement: {e}")
    
    # ============================================================
    # 3. PRÉDICTION AVEC LE MODÈLE
    # ============================================================
    try:
        print(f"  🤖 Exécution de la prédiction...")
        predictions = model.predict(processed_img, verbose=0)
        print(f"  ✓ Prédiction effectuée")
        
    except Exception as e:
        raise ValueError(f"❌ Erreur lors de la prédiction: {e}")
    
    # ============================================================
    # 4. FORMATAGE DES RÉSULTATS (CORRIGÉ POUR JSON)
    # ============================================================
    try:
        # Extraire les probabilités
        pred_probs = predictions[0]
        predicted_class_idx = int(np.argmax(pred_probs))  # Convertir en int Python
        predicted_class = class_names[predicted_class_idx]
        confidence = float(pred_probs[predicted_class_idx] * 100)  # Convertir en float Python
        
        print(f"  🎯 Résultat brut: {pred_probs}")
        print(f"  🏆 Classe prédite: {predicted_class} (index: {predicted_class_idx})")
        print(f"  📊 Confiance: {confidence:.2f}%")
        
        # Créer un dictionnaire détaillé des résultats (JSON serializable)
        all_predictions = []
        for i, (class_name, prob) in enumerate(zip(class_names, pred_probs)):
            prediction_data = {
                'class': str(class_name),  # S'assurer que c'est une string
                'probability': float(prob * 100),  # Convertir en float Python
                'probability_raw': float(prob),     # Valeur brute en float
                'is_predicted': bool(i == predicted_class_idx),  # bool Python, pas numpy.bool_
                'rank': int(i + 1)                   # int Python, pas numpy.int64
            }
            all_predictions.append(prediction_data)
        
        # Trier par probabilité décroissante
        all_predictions.sort(key=lambda x: x['probability'], reverse=True)
        
        # Mettre à jour les rangs après tri
        for i, pred in enumerate(all_predictions):
            pred['rank'] = int(i + 1)
        
        # Préparer la réponse finale (tous les types doivent être JSON serializable)
        result = {
            'predicted_class': str(predicted_class),
            'confidence': float(confidence),
            'all_predictions': all_predictions,
            'image_size': {
                'width': int(original_size[0]),     # int Python
                'height': int(original_size[1]),    # int Python
                'aspect_ratio': float(original_size[0] / original_size[1])  # float Python
            },
            'model_type': str(model_type),
            'processing_details': {
                'preprocess_source': str(PREPROCESS_SOURCE),
                'input_shape': list(processed_img.shape),  # Convertir tuple en list
                'top_3_predictions': [
                    str(f"{p['class']}: {p['probability']:.1f}%")
                    for p in all_predictions[:3]
                ]
            }
        }
        
        print(f"  ✅ Analyse terminée: {predicted_class} ({confidence:.1f}%)")
        
        return result
        
    except Exception as e:
        raise ValueError(f"❌ Erreur lors du formatage des résultats: {e}")

# ============================================================================
# TEST DIRECT
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🧪 TEST DU MODULE DE PRÉDICTION (JSON CORRIGÉ)")
    print("="*60)
    
    try:
        # Créer une image de test aléatoire
        print("\nCréation d'une image de test...")
        test_image = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        test_image_path = "test_image_temp.jpg"
        
        Image.fromarray(test_image).save(test_image_path)
        print(f"✓ Image de test créée: {test_image_path}")
        
        # Créer un modèle de test simple
        import tensorflow as tf
        print("\nCréation d'un modèle de test...")
        
        test_model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(150, 150, 3)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(3, activation='softmax')
        ])
        
        test_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
        print("✓ Modèle de test créé")
        
        # Tester la prédiction
        print("\nTest de prédiction...")
        class_names = ["rock", "paper", "scissors"]
        
        result = predict_image(
            image_path=test_image_path,
            model=test_model,
            model_type='simple_cnn',
            class_names=class_names
        )
        
        # Tester la sérialisation JSON
        print("\nTest de sérialisation JSON...")
        import json
        json_result = json.dumps(result, indent=2)
        print("✓ JSON serialization successful!")
        print(f"Sample JSON output:\n{json_result[:500]}...")
        
        print(f"\n" + "="*60)
        print("🎉 TEST RÉUSSI!")
        print(f"  • Classe prédite: {result['predicted_class']}")
        print(f"  • Confiance: {result['confidence']:.1f}%")
        print(f"  • Taille image: {result['image_size']['width']}x{result['image_size']['height']}")
        print("="*60)
        
        # Nettoyage
        import os
        if os.path.exists(test_image_path):
            os.remove(test_image_path)
            print(f"\n✓ Fichier de test nettoyé")
            
    except Exception as e:
        print(f"\n" + "="*60)
        print("💥 TEST ÉCHOUÉ!")
        print(f"  Erreur: {e}")
        print("="*60)
        import traceback
        traceback.print_exc()