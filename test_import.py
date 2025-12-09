import os
import sys

print("="*60)
print("TEST D'IMPORTATION")
print("="*60)

print("\n1. Python version:", sys.version)
print("\n2. Dossier courant:", os.getcwd())
print("\n3. Contenu du dossier courant:")
for item in os.listdir('.'):
    print(f"   - {item}")

print("\n4. Python path (sys.path):")
for path in sys.path:
    print(f"   - {path}")

print("\n5. Test import TensorFlow...")
try:
    import tensorflow as tf
    print(f"   ✓ TensorFlow {tf.__version__}")
except ImportError as e:
    print(f"   ✗ {e}")

print("\n6. Test import Flask...")
try:
    import flask
    print(f"   ✓ Flask {flask.__version__}")
except ImportError as e:
    print(f"   ✗ {e}")

print("\n7. Test import modules locaux...")
try:
    # Ajouter model au path
    model_path = os.path.join(os.getcwd(), 'model')
    if model_path not in sys.path:
        sys.path.append(model_path)
    
    import model_loader
    import predictor
    print("   ✓ Modules locaux chargés")
except ImportError as e:
    print(f"   ✗ {e}")

print("\n" + "="*60)
print("FIN DU TEST")
print("="*60)