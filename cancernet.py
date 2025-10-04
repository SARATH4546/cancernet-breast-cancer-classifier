"""
CancerNet: Convolutional Neural Network for Breast Cancer Classification
Designed for IDC (Invasive Ductal Carcinoma) detection in histopathology images
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import json
import os
from pathlib import Path
import logging
from config import Config


class CancerNet:
    """
    CancerNet CNN Architecture for Breast Cancer Classification
    Uses depthwise separable convolutions for efficiency
    """
    
    def __init__(self, config=None):
        self.config = config if config else Config()
        self.model = None
        self.history = None
        self.setup_logging()
        
    def setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=getattr(logging, self.config.LOG_LEVEL),
            format=self.config.LOG_FORMAT,
            handlers=[
                logging.FileHandler(self.config.LOGS_DIR / 'training.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    @staticmethod
    def build_model(input_shape=(50, 50, 3), num_classes=1):  # FIXED: Changed to 1
        """
        Build CancerNet CNN architecture
        
        Args:
            input_shape: Shape of input images (height, width, channels)
            num_classes: Number of output classes (1 for binary classification)
            
        Returns:
            Compiled Keras model
        """
        model = models.Sequential([
            # Input layer with batch normalization
            layers.Input(shape=input_shape),
            layers.BatchNormalization(),
            
            # First convolutional block
            layers.SeparableConv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.SeparableConv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second convolutional block
            layers.SeparableConv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.SeparableConv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third convolutional block
            layers.SeparableConv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.SeparableConv2D(128, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth convolutional block
            layers.SeparableConv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            
            # Fully connected layers
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output layer - FIXED: Always use sigmoid for binary classification
            layers.Dense(1, activation='sigmoid')  # FIXED: 1 output with sigmoid
        ])
        
        return model
    
    def compile_model(self, learning_rate=0.001):
        """Compile the model with optimizer and loss function"""
        if self.model is None:
            self.model = self.build_model(
                input_shape=self.config.INPUT_SHAPE,
                num_classes=1  # FIXED: Always 1 for binary classification
            )
        
        optimizer = Adam(learning_rate=learning_rate)
        
        # FIXED: Always use binary classification settings
        loss = 'binary_crossentropy'
        metrics = ['accuracy', 'precision', 'recall']
            
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
        
        self.logger.info(f"Model compiled with learning rate: {learning_rate}")
        return self.model
    
    def prepare_data_generators(self):
        """Prepare data generators for training, validation, and testing"""
        
        # Training data generator with augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=self.config.ROTATION_RANGE,
            width_shift_range=self.config.WIDTH_SHIFT_RANGE,
            height_shift_range=self.config.HEIGHT_SHIFT_RANGE,
            shear_range=self.config.SHEAR_RANGE,
            zoom_range=self.config.ZOOM_RANGE,
            horizontal_flip=self.config.HORIZONTAL_FLIP,
            fill_mode=self.config.FILL_MODE
        )
        
        # Validation and test data generators (no augmentation)
        val_test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create generators - FIXED: Always use binary class mode
        train_generator = train_datagen.flow_from_directory(
            str(self.config.TRAIN_PATH),
            target_size=self.config.IMAGE_SIZE,
            batch_size=self.config.BATCH_SIZE,
            class_mode='binary',  # FIXED: Always binary
            shuffle=True
        )
        
        validation_generator = val_test_datagen.flow_from_directory(
            str(self.config.VALIDATION_PATH),
            target_size=self.config.IMAGE_SIZE,
            batch_size=self.config.BATCH_SIZE,
            class_mode='binary',  # FIXED: Always binary
            shuffle=False
        )
        
        test_generator = val_test_datagen.flow_from_directory(
            str(self.config.TEST_PATH),
            target_size=self.config.IMAGE_SIZE,
            batch_size=self.config.BATCH_SIZE,
            class_mode='binary',  # FIXED: Always binary
            shuffle=False
        )
        
        self.logger.info("Data generators prepared successfully")
        return train_generator, validation_generator, test_generator
    
    def setup_callbacks(self):
        """Setup training callbacks"""
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=self.config.EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=self.config.REDUCE_LR_FACTOR,
                patience=self.config.REDUCE_LR_PATIENCE,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                filepath=str(self.config.MODELS_DIR / self.config.MODEL_NAME),
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            )
        ]
        
        return callbacks
    
    def train(self, epochs=None):
        """Train the CancerNet model"""
        if epochs is None:
            epochs = self.config.EPOCHS
            
        self.logger.info("Starting model training...")
        
        # Prepare data
        train_gen, val_gen, test_gen = self.prepare_data_generators()
        
        # Compile model
        if self.model is None:
            self.compile_model(self.config.LEARNING_RATE)
        
        # Setup callbacks
        callbacks = self.setup_callbacks()
        
        # Calculate steps per epoch
        steps_per_epoch = train_gen.samples // self.config.BATCH_SIZE
        validation_steps = val_gen.samples // self.config.BATCH_SIZE
        
        # Train the model
        self.history = self.model.fit(
            train_gen,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            validation_data=val_gen,
            validation_steps=validation_steps,
            class_weight=self.config.CLASS_WEIGHTS,
            callbacks=callbacks,
            verbose=1
        )
        
        self.logger.info("Training completed!")
        
        # Save training history
        self.save_training_history()
        
        return self.history
    
    def evaluate(self, test_generator=None):
        """Evaluate the model on test data"""
        if test_generator is None:
            _, _, test_generator = self.prepare_data_generators()
        
        self.logger.info("Evaluating model on test data...")
        
        # Evaluate the model
        test_loss, test_accuracy = self.model.evaluate(test_generator, verbose=1)[:2]  # FIXED: Handle extra metrics
        
        # Generate predictions
        predictions = self.model.predict(test_generator, verbose=1)
        
        # Get true labels
        true_labels = test_generator.classes
        
        # Convert predictions to class labels - FIXED: Always binary
        predicted_labels = (predictions > 0.5).astype(int).flatten()
        
        # Generate classification report
        report = classification_report(
            true_labels, 
            predicted_labels, 
            target_names=self.config.CLASS_NAMES,
            output_dict=True
        )
        
        # Generate confusion matrix
        cm = confusion_matrix(true_labels, predicted_labels)
        
        self.logger.info(f"Test Accuracy: {test_accuracy:.4f}")
        self.logger.info("Classification Report:")
        self.logger.info(classification_report(true_labels, predicted_labels, target_names=self.config.CLASS_NAMES))
        
        return {
            'test_accuracy': test_accuracy,
            'test_loss': test_loss,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': predictions,
            'true_labels': true_labels
        }
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            self.logger.error("No training history available. Train the model first.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('CancerNet Training History', fontsize=16)
        
        # Plot training & validation accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Plot training & validation loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Plot learning rate if available
        if 'lr' in self.history.history:
            axes[1, 0].plot(self.history.history['lr'])
            axes[1, 0].set_title('Learning Rate')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].grid(True)
        
        # Plot precision and recall if available
        if 'precision' in self.history.history:
            axes[1, 1].plot(self.history.history['precision'], label='Training Precision')
            axes[1, 1].plot(self.history.history['val_precision'], label='Validation Precision')
            axes[1, 1].plot(self.history.history['recall'], label='Training Recall')
            axes[1, 1].plot(self.history.history['val_recall'], label='Validation Recall')
            axes[1, 1].set_title('Precision & Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Score')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(self.config.MODELS_DIR / 'training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrix(self, cm, class_names=None):
        """Plot confusion matrix"""
        if class_names is None:
            class_names = self.config.CLASS_NAMES
            
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix - CancerNet')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.savefig(self.config.MODELS_DIR / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_training_history(self):
        """Save training history to JSON file"""
        if self.history is not None:
            history_dict = {k: [float(x) for x in v] for k, v in self.history.history.items()}
            with open(self.config.MODELS_DIR / self.config.TRAINING_HISTORY_NAME, 'w') as f:
                json.dump(history_dict, f, indent=4)
            self.logger.info("Training history saved successfully")
    
    def load_model(self, model_path=None):
        """Load a trained model"""
        if model_path is None:
            model_path = self.config.MODELS_DIR / self.config.MODEL_NAME
        
        self.model = keras.models.load_model(str(model_path))
        self.logger.info(f"Model loaded from {model_path}")
        return self.model
    
    def predict_single_image(self, image_path):
        """Predict cancer probability for a single image"""
        if self.model is None:
            raise ValueError("Model not loaded. Load or train a model first.")
        
        # Load and preprocess image
        img = keras.preprocessing.image.load_img(
            image_path, 
            target_size=self.config.IMAGE_SIZE
        )
        img_array = keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        
        # Make prediction
        prediction = self.model.predict(img_array)
        
        # FIXED: Always binary classification
        confidence = prediction[0][0]
        predicted_class = 1 if confidence > 0.5 else 0
        
        result = {
            'predicted_class': predicted_class,
            'class_name': self.config.CLASS_NAMES[predicted_class],
            'confidence': float(confidence),
            'raw_prediction': prediction.tolist()
        }
        
        return result


def main():
    """Main training function"""
    # Create configuration and directories
    config = Config()
    config.create_directories()
    
    # Initialize CancerNet
    cancer_net = CancerNet(config)
    
    # Build and compile model
    model = cancer_net.compile_model()
    
    # Print model summary
    print("CancerNet Architecture Summary:")
    print("=" * 50)
    model.summary()
    
    # Note: Uncomment the following lines when you have prepared data
    # print(f"\nStarting training for {config.EPOCHS} epochs...")
    # history = cancer_net.train()
    # 
    # print("\nEvaluating model...")
    # results = cancer_net.evaluate()
    # 
    # print("\nPlotting results...")
    # cancer_net.plot_training_history()
    # cancer_net.plot_confusion_matrix(results['confusion_matrix'])
    
    print("\nModel architecture created successfully!")
    print("To train the model, prepare your data and uncomment the training code.")


if __name__ == "__main__":
    main()
