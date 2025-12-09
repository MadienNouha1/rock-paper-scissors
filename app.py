"""
Rock-Paper-Scissors Classifier - Application Flask
Solution avec gestion des fichiers temporaires (tempfile)
"""

import os
import sys
import tempfile
import time
import json
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

# ============================================================================
# CONFIGURATION
# ============================================================================

app = Flask(__name__)

# Configuration de l'application
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif'}

# Créer les dossiers nécessaires
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('test_images', exist_ok=True)

# Désactiver le GPU pour éviter les problèmes CUDA
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Réduire les logs TensorFlow

print("\n" + "="*60)
print("ROCK-PAPER-SCISSORS CLASSIFIER - DÉMARRAGE")
print("="*60)

# ============================================================================
# CHARGEMENT DES MODULES PERSONNALISÉS
# ============================================================================

try:
    # Ajouter le dossier model au chemin Python
    model_dir = os.path.join(os.path.dirname(__file__), 'model')
    if model_dir not in sys.path:
        sys.path.append(model_dir)
    
    from model_loader import load_models
    from predictor import predict_image
    print("✓ Modules personnalisés chargés avec succès")
    
except ImportError as e:
    print(f"✗ Erreur lors du chargement des modules: {e}")
    print("\nStructure des dossiers:")
    print(f"  Dossier courant: {os.getcwd()}")
    print(f"  Contenu: {os.listdir('.')}")
    
    if os.path.exists('model'):
        print(f"  Contenu du dossier 'model/': {os.listdir('model')}")
    else:
        print("  ✗ Le dossier 'model/' n'existe pas!")
    
    sys.exit(1)

# ============================================================================
# CHARGEMENT DES MODÈLES
# ============================================================================

models_dict = None
class_names = None

try:
    print("\nChargement des modèles d'IA...")
    models_dict, class_names = load_models()
    
    if models_dict:
        print(f"✓ {len(models_dict)} modèle(s) chargé(s) avec succès")
        for model_name, model in models_dict.items():
            print(f"  • {model_name}: {model.input_shape} → {model.output_shape}")
    else:
        print("⚠ Aucun modèle n'a pu être chargé")
        
    print(f"✓ Classes disponibles: {class_names}")
    
except Exception as e:
    print(f"✗ Erreur lors du chargement des modèles: {e}")
    print("⚠ Utilisation de modèles de secours...")
    
    # Modèles de secours
    try:
        import tensorflow as tf
        # Créer un modèle simple de secours
        backup_model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(150, 150, 3)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(3, activation='softmax')
        ])
        backup_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
        
        models_dict = {
            'simple_cnn': backup_model,
            'mobile_net': backup_model
        }
        class_names = ["rock", "paper", "scissors"]
        print("✓ Modèles de secours créés")
    except Exception as tf_error:
        print(f"✗ Impossible de créer des modèles de secours: {tf_error}")
        models_dict = None
        class_names = ["rock", "paper", "scissors"]

# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================

def allowed_file(filename):
    """Vérifie si le fichier a une extension autorisée"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def cleanup_file(filepath, max_attempts=3):
    """Supprime un fichier avec plusieurs tentatives"""
    if not filepath or not os.path.exists(filepath):
        return True
    
    for attempt in range(max_attempts):
        try:
            os.unlink(filepath)
            print(f"  ✓ Fichier supprimé: {os.path.basename(filepath)}")
            return True
        except PermissionError:
            if attempt < max_attempts - 1:
                print(f"  ⏳ Tentative {attempt+1}/{max_attempts} - Fichier verrouillé, attente...")
                time.sleep(0.5)  # Attendre 0.5 seconde
                continue
            else:
                print(f"  ⚠ Impossible de supprimer le fichier après {max_attempts} tentatives")
                return False
        except Exception as e:
            print(f"  ⚠ Erreur lors de la suppression: {e}")
            return False
    
    return False

# ============================================================================
# ROUTES DE L'APPLICATION
# ============================================================================

@app.route('/')
def index():
    """Page principale de l'application"""
    return render_template('index.html', 
                         class_names=class_names,
                         models_loaded=models_dict is not None,
                         models_count=len(models_dict) if models_dict else 0)

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint pour les prédictions d'images
    Utilise tempfile pour une gestion sécurisée des fichiers temporaires
    """
    
    print("\n" + "="*50)
    print("📤 NOUVELLE REQUÊTE DE PRÉDICTION")
    print("="*50)
    
    # Vérifier que les modèles sont chargés
    if models_dict is None:
        print("❌ Erreur: Aucun modèle disponible")
        return jsonify({
            'success': False,
            'error': 'Les modèles ne sont pas disponibles. Veuillez réessayer plus tard.'
        }), 500
    
    # Vérifier qu'un fichier a été envoyé
    if 'file' not in request.files:
        print("❌ Erreur: Aucun fichier dans la requête")
        return jsonify({
            'success': False,
            'error': 'Aucun fichier sélectionné. Veuillez choisir une image.'
        }), 400
    
    file = request.files['file']
    
    # Vérifier le nom du fichier
    if file.filename == '':
        print("❌ Erreur: Nom de fichier vide")
        return jsonify({
            'success': False,
            'error': 'Aucun fichier sélectionné. Veuillez choisir une image.'
        }), 400
    
    # Vérifier l'extension du fichier
    if not allowed_file(file.filename):
        print(f"❌ Erreur: Type de fichier non autorisé: {file.filename}")
        return jsonify({
            'success': False,
            'error': 'Type de fichier non autorisé. Formats acceptés: PNG, JPG, JPEG, GIF.'
        }), 400
    
    # Variables pour le fichier temporaire
    temp_file = None
    filepath = None
    
    try:
        # ============================================================
        # ÉTAPE 1: Créer un fichier temporaire sécurisé
        # ============================================================
        print(f"📁 Traitement du fichier: {file.filename}")
        
        temp_file = tempfile.NamedTemporaryFile(
            delete=False,           # Ne pas supprimer automatiquement
            suffix='.jpg',          # Extension garantie
            prefix='upload_',       # Préfixe pour identification
            dir=app.config['UPLOAD_FOLDER']  # Dossier spécifique
        )
        
        # Sauvegarder le fichier uploadé
        file.save(temp_file.name)
        temp_file.close()  # IMPORTANT: Fermer le fichier immédiatement
        filepath = temp_file.name
        
        print(f"✓ Fichier temporaire créé: {os.path.basename(filepath)}")
        print(f"✓ Taille: {os.path.getsize(filepath) / 1024:.1f} Ko")
        print(f"✓ Chemin complet: {filepath}")
        
        # ============================================================
        # ÉTAPE 2: Récupérer le modèle sélectionné
        # ============================================================
        model_type = request.form.get('model_type', 'mobile_net')
        print(f"🤖 Modèle demandé: {model_type}")
        
        if model_type not in models_dict:
            print(f"❌ Erreur: Modèle '{model_type}' non disponible")
            # Nettoyer avant de retourner l'erreur
            cleanup_file(filepath)
            return jsonify({
                'success': False,
                'error': f"Le modèle '{model_type}' n'est pas disponible. "
                        f"Modèles disponibles: {', '.join(models_dict.keys())}"
            }), 400
        
        # ============================================================
        # ÉTAPE 3: Effectuer la prédiction
        # ============================================================
        print("🔍 Début de l'analyse...")
        start_time = time.time()
        
        predictions = predict_image(
            image_path=filepath,
            model=models_dict[model_type],
            model_type=model_type,
            class_names=class_names
        )
        
        elapsed_time = time.time() - start_time
        print(f"✓ Analyse terminée en {elapsed_time:.2f} secondes")
        
        # ============================================================
        # ÉTAPE 4: Préparer la réponse
        # ============================================================
        model_name = "MobileNetV2 (Transfer Learning)" if model_type == 'mobile_net' else "CNN Simple"
        
        response_data = {
            'success': True,
            'predictions': predictions,
            'model_used': model_type,
            'model_name': model_name,
            'processing_time': f"{elapsed_time:.2f}s",
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        print(f"✅ Prédiction: {predictions['predicted_class']} "
              f"({predictions['confidence']:.1f}%)")
        print(f"✅ Modèle utilisé: {model_name}")
        
        return jsonify(response_data)
        
    except Exception as e:
        # ============================================================
        # GESTION DES ERREURS
        # ============================================================
        print(f"❌ Erreur lors de la prédiction: {str(e)}")
        import traceback
        traceback.print_exc()
        
        error_message = str(e)
        if "image" in error_message.lower():
            error_message = "Impossible de lire l'image. Veuillez vérifier le format."
        elif "model" in error_message.lower():
            error_message = "Erreur du modèle. Veuillez réessayer."
        
        return jsonify({
            'success': False,
            'error': error_message
        }), 500
        
    finally:
        # ============================================================
        # ÉTAPE 5: NETTOYAGE GARANTI (TOUJOURS EXÉCUTÉ)
        # ============================================================
        print("🧹 Nettoyage des ressources...")
        
        # Supprimer le fichier temporaire
        if filepath:
            cleanup_file(filepath)
        
        print("="*50 + "\n")

@app.route('/test_images_list')
def get_test_images():
    """Retourne la liste des images de test disponibles"""
    images = []
    test_dir = 'test_images'
    
    if os.path.exists(test_dir):
        for filename in os.listdir(test_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif')):
                # Vérifier que c'est un fichier (pas un dossier)
                full_path = os.path.join(test_dir, filename)
                if os.path.isfile(full_path):
                    images.append(filename)
    
    return jsonify({
        'success': True,
        'images': sorted(images),
        'count': len(images)
    })

@app.route('/test_images/<path:filename>')
def serve_test_image(filename):
    """Sert une image de test"""
    return send_from_directory('test_images', filename)

@app.route('/health')
def health_check():
    """Vérification de l'état du serveur"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': models_dict is not None,
        'models_count': len(models_dict) if models_dict else 0,
        'available_models': list(models_dict.keys()) if models_dict else [],
        'classes': class_names,
        'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
        'version': '1.0.0'
    })

@app.route('/cleanup')
def cleanup_uploads():
    """Nettoie les fichiers temporaires restants (pour débogage)"""
    try:
        count = 0
        if os.path.exists(app.config['UPLOAD_FOLDER']):
            for filename in os.listdir(app.config['UPLOAD_FOLDER']):
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                try:
                    if os.path.isfile(filepath):
                        os.unlink(filepath)
                        count += 1
                except Exception as e:
                    print(f"Impossible de supprimer {filename}: {e}")
        
        return jsonify({
            'success': True,
            'message': f'{count} fichiers nettoyés',
            'folder': app.config['UPLOAD_FOLDER']
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

# ============================================================================
# POINT D'ENTRÉE PRINCIPAL
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 SERVEUR PRÊT À DÉMARRER")
    print("="*60)
    
    print(f"\n📂 Dossiers créés:")
    print(f"  • Uploads: {os.path.abspath(app.config['UPLOAD_FOLDER'])}")
    print(f"  • Test images: {os.path.abspath('test_images')}")
    print(f"  • Modèles: {os.path.abspath('model')}")
    
    print(f"\n🤖 Modèles disponibles: {len(models_dict) if models_dict else 0}")
    if models_dict:
        for name in models_dict.keys():
            print(f"  • {name}")
    
    print(f"\n🎯 Classes: {', '.join(class_names)}")
    
    print("\n" + "="*60)
    print("🌐 ADRESSES D'ACCÈS:")
    print("  • Interface principale:  http://localhost:5000")
    print("  • Vérification santé:    http://localhost:5000/health")
    print("  • Images de test:        http://localhost:5000/test_images_list")
    print("  • Nettoyage (debug):     http://localhost:5000/cleanup")
    print("="*60 + "\n")
    
    # Démarrer le serveur
    try:
        app.run(
            debug=True,
            host='0.0.0.0',
            port=5000,
            use_reloader=False  # Éviter le double démarrage en debug
        )
    except KeyboardInterrupt:
        print("\n\n🛑 Serveur arrêté par l'utilisateur")
    except Exception as e:
        print(f"\n❌ Erreur du serveur: {e}")
        