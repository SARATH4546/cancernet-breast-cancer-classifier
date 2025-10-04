"""
Basic functionality test without complex dependencies
"""
import os
import sys

print("🔬 CancerNet Basic Test")
print("=" * 40)

# Test 1: Check directories
directories = ['data', 'models', 'templates', 'static', 'logs']
for directory in directories:
    if os.path.exists(directory):
        print(f"✅ Directory {directory}/ exists")
    else:
        print(f"❌ Directory {directory}/ missing")

print("\n📦 Testing Package Imports:")

# Test 2: Import essential packages
try:
    import tensorflow as tf
    print(f"✅ TensorFlow {tf.__version__}")
except ImportError as e:
    print(f"❌ TensorFlow failed: {e}")

try:
    from PIL import Image
    print("✅ Pillow (PIL) works")
except ImportError as e:
    print(f"❌ Pillow failed: {e}")

try:
    import flask
    print("✅ Flask works")
except ImportError as e:
    print(f"❌ Flask failed: {e}")

# Test 3: Basic TensorFlow functionality
try:
    # Create a simple neural network
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(10, activation='relu', input_shape=(1,)),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    print("✅ TensorFlow model creation works")
except Exception as e:
    print(f"❌ TensorFlow model creation failed: {e}")

print("\n🎯 Basic test completed!")
print("If you see checkmarks above, core functionality is working.")
