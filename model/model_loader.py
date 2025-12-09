"""
Chargeur de modèles - Version pour modèles entraînés localement
"""

import os
import json

def load_models():
    """
    Charge les modèles entraînés localement
    """
    
    models_dict = {}
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    print(f"📂 Dossier des modèles: {current_dir}")
    
    # ============================================================
    # LISTE DES MODÈLES ENTRÂINÉS DISPONIBLES
    # ============================================================
    
    trained_models = {
        'simple_cnn': 'simple_cnn_trained_local.h5',
        'mobile_net': 'mobile_net_trained_local.h5',
        # Fichiers de secours si les entraînés n'existent pas
        'simple_cnn_backup': 'simple_cnn_local.h5',
        'mobile_net_backup': 'test_model_local.h5'
    }
    
    print("\n🔍 Recherche des modèles entraînés...")
    
    # Vérifier quels modèles sont disponibles
    available_models = {}
    for name, filename in trained_models.items():
        filepath = os.path.join(current_dir, filename)
        if os.path.exists(filepath):
            size_mb = os.path.getsize(filepath) / (1024 * 1024)
            available_models[name] = {
                'path': filepath,
                'size': size_mb,
                'is_trained': 'trained' in filename
            }
            status = "✓ ENTRÂINÉ" if 'trained' in filename else "✓ DE SECOURS"
            print(f"  {status} {filename} ({size_mb:.1f} Mo)")
    
    # ============================================================
    # CHARGEMENT DES CLASSES
    # ============================================================
    
    class_names_path = os.path.join(current_dir, 'class_names.json')
    try:
        with open(class_names_path, 'r', encoding='utf-8') as f:
            class_names = json.load(f)
        print(f"\n🎯 Classes: {class_names}")
    except Exception as e:
        print(f"\n⚠ Erreur chargement classes: {e}")
        class_names = ["rock", "paper", "scissors"]
        print(f"  Utilisation par défaut: {class_names}")
    
    # ============================================================
    # CHARGEMENT DES MODÈLES AVEC TENSORFLOW
    # ============================================================
    
    try:
        import tensorflow as tf
        print(f"\n🔧 TensorFlow version: {tf.__version__}")
        
        # PRÉFÉRENCE: Modèles entraînés d'abord, sinon modèles de secours
        
        # 1. ESSAYER DE CHARGER LE CNN SIMPLE ENTRÂINÉ
        print("\n" + "-"*40)
        print("1. Chargement CNN Simple entraîné...")
        
        if 'simple_cnn' in available_models:
            try:
                models_dict['simple_cnn'] = tf.keras.models.load_model(
                    available_models['simple_cnn']['path']
                )
                print(f"  ✓ CNN Simple ENTRÂINÉ chargé")
                print(f"    • Précision estimée: ~70-80%")
            except Exception as e:
                print(f"  ✗ Erreur: {str(e)[:80]}...")
                # Essayer le modèle de secours
                if 'simple_cnn_backup' in available_models:
                    models_dict['simple_cnn'] = tf.keras.models.load_model(
                        available_models['simple_cnn_backup']['path']
                    )
                    print(f"  ✓ CNN Simple de secours chargé")
        
        # 2. ESSAYER DE CHARGER LE MOBILE NET ENTRÂINÉ
        print("\n" + "-"*40)
        print("2. Chargement MobileNetV2 entraîné...")
        
        if 'mobile_net' in available_models:
            try:
                models_dict['mobile_net'] = tf.keras.models.load_model(
                    available_models['mobile_net']['path']
                )
                print(f"  ✓ MobileNetV2 ENTRÂINÉ chargé")
                print(f"    • Précision estimée: ~85-95%")
            except Exception as e:
                print(f"  ✗ Erreur: {str(e)[:80]}...")
                # Essayer le modèle de secours
                if 'mobile_net_backup' in available_models:
                    models_dict['mobile_net'] = tf.keras.models.load_model(
                        available_models['mobile_net_backup']['path']
                    )
                    print(f"  ✓ MobileNetV2 de secours chargé")
        
        # ============================================================
        # VÉRIFICATION FINALE
        # ============================================================
        print("\n" + "-"*40)
        
        if models_dict:
            trained_count = sum(1 for name in models_dict.keys() 
                              if 'trained' in available_models.get(name, {}).get('path', ''))
            
            print(f"✅ {len(models_dict)} modèle(s) chargé(s)")
            print(f"   • Modèles entraînés: {trained_count}/{len(models_dict)}")
            
            for name, model in models_dict.items():
                is_trained = 'trained' in available_models.get(name, {}).get('path', '')
                status = "ENTRÂINÉ" if is_trained else "NON ENTRÂINÉ"
                print(f"   • {name}: {status} - {model.input_shape[1:]} → {model.output_shape[1:]}")
        else:
            print("⚠ Aucun modèle n'a pu être chargé")
            print("   Exécutez 'python train_local_models.py' d'abord")
            
    except ImportError as e:
        print(f"\n❌ Erreur: TensorFlow n'est pas installé")
        print(f"   Détail: {e}")
        raise
    except Exception as e:
        print(f"\n❌ Erreur inattendue: {e}")
        raise
    
    return models_dict, class_names

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🧪 TEST DES MODÈLES ENTRÂINÉS")
    print("="*60)
    
    try:
        models, classes = load_models()
        print(f"\n" + "="*60)
        print("🎉 CHARGEMENT RÉUSSI!")
        print("="*60)
    except Exception as e:
        print(f"\n" + "="*60)
        print("💥 ÉCHEC DU CHARGEMENT!")
        print("="*60)
        import traceback
        traceback.print_exc()