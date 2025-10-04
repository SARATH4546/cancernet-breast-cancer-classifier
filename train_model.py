"""
Complete Training Script for CancerNet Breast Cancer Classifier
This script handles the entire training pipeline from data loading to model evaluation
"""

import os
import sys
import json
import logging
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Import TensorFlow and suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import roc_curve, auc

# Import our modules
from config import Config
from cancernet import CancerNet
from data_preprocessing import IDCDataPreprocessor

def setup_gpu():
    """Setup GPU if available"""
    print("🔧 Checking GPU availability...")
    
    # Check if GPU is available
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            # Currently, memory growth needs to be the same across GPUs
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logical_gpus = tf.config.experimental.list_logical_devices('GPU')
            print(f"✅ GPU detected: {len(gpus)} Physical GPUs, {len(logical_gpus)} Logical GPUs")
        except RuntimeError as e:
            print(f"❌ GPU setup error: {e}")
    else:
        print("⚠️ No GPU detected. Training will use CPU.")

def train_model():
    """Main training function"""
    print("=" * 60)
    print("🚀 STARTING CANCERNET TRAINING PIPELINE")
    print("=" * 60)
    
    # Setup
    config = Config()
    config.create_directories()
    setup_gpu()
    
    # Initialize model
    print("\n📊 Initializing CancerNet model...")
    cancer_net = CancerNet(config)
    
    # Build and compile model
    model = cancer_net.compile_model()
    print("✅ Model compiled successfully!")
    
    # Print model summary
    print("\n🏗️ CancerNet Architecture:")
    print("-" * 40)
    model.summary()
    
    # Check if processed data exists
    if not (config.TRAIN_PATH / "0").exists() or not (config.TRAIN_PATH / "1").exists():
        print("\n❌ Processed data not found!")
        print("Please run data preprocessing first:")
        print("python data_preprocessing.py")
        return False
    
    # Start training
    print(f"\n🎯 Starting training for {config.EPOCHS} epochs...")
    print(f"📈 Batch size: {config.BATCH_SIZE}")
    print(f"🎚️ Learning rate: {config.LEARNING_RATE}")
    
    try:
        # Train the model
        history = cancer_net.train()
        
        print("\n✅ Training completed successfully!")
        
        # Plot training history
        print("📊 Generating training plots...")
        cancer_net.plot_training_history()
        
        # Evaluate model
        print("\n🔍 Evaluating model on test data...")
        results = cancer_net.evaluate()
        
        # Print detailed results
        print(f"\n📋 FINAL RESULTS:")
        print(f"Test Accuracy: {results['test_accuracy']:.4f}")
        print(f"Test Loss: {results['test_loss']:.4f}")
        
        # Print classification report
        print("\n📊 Classification Report:")
        print("-" * 40)
        print(classification_report(
            results['true_labels'], 
            (results['predictions'] > 0.5).astype(int).flatten(),
            target_names=config.CLASS_NAMES
        ))
        
        # Plot confusion matrix
        cancer_net.plot_confusion_matrix(results['confusion_matrix'])
        
        # Save additional results
        save_results(results, config)
        
        print("\n🎉 Training pipeline completed successfully!")
        print(f"📁 Model saved: {config.MODELS_DIR / config.MODEL_NAME}")
        print(f"📈 Plots saved: {config.MODELS_DIR}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Training failed: {str(e)}")
        return False

def save_results(results, config):
    """Save detailed results to files"""
    
    # Save detailed results
    results_dict = {
        'test_accuracy': float(results['test_accuracy']),
        'test_loss': float(results['test_loss']),
        'classification_report': results['classification_report'],
        'confusion_matrix': results['confusion_matrix'].tolist(),
        'timestamp': datetime.now().isoformat()
    }
    
    with open(config.MODELS_DIR / 'evaluation_results.json', 'w') as f:
        json.dump(results_dict, f, indent=4)
    
    print("💾 Results saved to evaluation_results.json")

def quick_test():
    """Quick test of a single image prediction"""
    print("\n🧪 Running quick test...")
    
    config = Config()
    cancer_net = CancerNet(config)
    
    # Try to load model
    model_path = config.MODELS_DIR / config.MODEL_NAME
    if model_path.exists():
        cancer_net.load_model(model_path)
        print("✅ Model loaded for testing")
        
        # Test if we can make predictions
        # Create a dummy image for testing
        test_image = np.random.rand(1, 50, 50, 3)
        prediction = cancer_net.model.predict(test_image, verbose=0)
        
        print(f"🔮 Test prediction: {prediction[0][0]:.4f}")
        print("✅ Model is ready for inference!")
        
    else:
        print("❌ No trained model found. Please run training first.")

if __name__ == "__main__":
    print("CancerNet Training Pipeline")
    print("Breast Cancer Classification using Deep Learning")
    print()
    
    # Check command line arguments
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        quick_test()
    else:
        success = train_model()
        
        if success:
            print("\n🔄 Running quick test...")
            quick_test()
        else:
            print("\n❌ Training failed. Please check the logs.")
            sys.exit(1)