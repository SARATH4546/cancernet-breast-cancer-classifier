from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from flask_cors import CORS
import os
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import base64
import json
from pathlib import Path
import logging
from datetime import datetime
import uuid

# Import our custom modules
from config import Config
from cancernet import CancerNet

# Define model path
MODEL_PATH = "models/simple_cancernet.h5"  # This is the model we trained successfully

# Check if model exists
if os.path.exists(MODEL_PATH):
    print(f"✅ Loading model from: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded successfully!")
else:
    print(f"❌ Model not found at: {MODEL_PATH}")
    print("Available files:")
    if os.path.exists("models"):
        for file in os.listdir("models"):
            print(f"  - models/{file}")
    model = None
    
# Initialize Flask app
app = Flask(__name__)
app.config.from_object(Config)
CORS(app)

# Initialize configuration and model
config = Config()
cancer_net = CancerNet(config)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOGS_DIR / 'app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Global variable to store loaded model
model_loaded = False

def load_model():
    """Load the trained CancerNet model"""
    global model_loaded
    try:
        model_path = config.MODELS_DIR / config.MODEL_NAME
        if model_path.exists():
            cancer_net.load_model(model_path)
            model_loaded = True
            logger.info("Model loaded successfully")
            return True
        else:
            logger.warning(f"Model file not found: {model_path}")
            return False
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return False

def allowed_file(filename):
    """Check if uploaded file has allowed extension"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in config.ALLOWED_EXTENSIONS

def preprocess_image(image_file):
    """Preprocess uploaded image for prediction"""
    try:
        # Open image
        image = Image.open(image_file)
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize to model input size
        image = image.resize(config.IMAGE_SIZE)
        
        # Convert to numpy array and normalize
        image_array = np.array(image) / 255.0
        
        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)
        
        return image_array
    except Exception as e:
        logger.error(f"Error preprocessing image: {e}")
        return None

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html', model_loaded=model_loaded)

@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    """Handle file upload and prediction"""
    if request.method == 'POST':
        # Check if file was uploaded
        if 'file' not in request.files:
            flash('No file selected')
            return redirect(request.url)
        
        file = request.files['file']
        
        if file.filename == '':
            flash('No file selected')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            try:
                # Check if model is loaded
                if not model_loaded:
                    if not load_model():
                        flash('Model not available. Please train the model first.')
                        return redirect(url_for('index'))
                
                # Generate unique filename
                filename = str(uuid.uuid4()) + '.' + file.filename.rsplit('.', 1)[1].lower()
                filepath = config.UPLOAD_FOLDER / filename
                
                # Save uploaded file
                file.save(str(filepath))
                
                # Preprocess image
                file.seek(0)  # Reset file pointer
                image_array = preprocess_image(file)
                
                if image_array is None:
                    flash('Error processing image')
                    return redirect(request.url)
                
                # Make prediction
                prediction = cancer_net.model.predict(image_array)
                
                # Process results
                if config.NUM_CLASSES == 2:
                    confidence = float(prediction[0][0])
                    predicted_class = 1 if confidence > 0.5 else 0
                    malignant_probability = confidence if predicted_class == 1 else 1 - confidence
                else:
                    predicted_class = int(np.argmax(prediction))
                    confidence = float(np.max(prediction))
                    malignant_probability = float(prediction[0][1]) if config.NUM_CLASSES == 2 else confidence
                
                result = {
                    'filename': file.filename,
                    'predicted_class': predicted_class,
                    'class_name': config.CLASS_NAMES[predicted_class],
                    'confidence': confidence,
                    'malignant_probability': malignant_probability,
                    'benign_probability': 1 - malignant_probability if config.NUM_CLASSES == 2 else 1 - confidence,
                    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                }
                
                # Convert image to base64 for display
                image_display = Image.open(str(filepath))
                buffered = io.BytesIO()
                image_display.save(buffered, format="PNG")
                img_str = base64.b64encode(buffered.getvalue()).decode()
                
                # Clean up uploaded file
                filepath.unlink()
                
                logger.info(f"Prediction made: {result['class_name']} with {confidence:.3f} confidence")
                
                return render_template('result.html', 
                                     result=result, 
                                     image_data=img_str)
                
            except Exception as e:
                logger.error(f"Error during prediction: {e}")
                flash(f'Error processing image: {str(e)}')
                return redirect(request.url)
        else:
            flash('Invalid file type. Please upload PNG, JPG, JPEG, GIF, BMP, or TIFF images.')
            return redirect(request.url)
    
    return render_template('upload.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        # Check if model is loaded
        if not model_loaded:
            if not load_model():
                return jsonify({
                    'error': 'Model not available',
                    'message': 'Please train the model first'
                }), 503
        
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '' or not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file'}), 400
        
        # Preprocess image
        image_array = preprocess_image(file)
        
        if image_array is None:
            return jsonify({'error': 'Error processing image'}), 400
        
        # Make prediction
        prediction = cancer_net.model.predict(image_array)
        
        # Process results
        if config.NUM_CLASSES == 2:
            confidence = float(prediction[0][0])
            predicted_class = 1 if confidence > 0.5 else 0
            malignant_probability = confidence if predicted_class == 1 else 1 - confidence
        else:
            predicted_class = int(np.argmax(prediction))
            confidence = float(np.max(prediction))
            malignant_probability = float(prediction[0][1]) if len(prediction[0]) > 1 else confidence
        
        result = {
            'predicted_class': predicted_class,
            'class_name': config.CLASS_NAMES[predicted_class],
            'confidence': confidence,
            'malignant_probability': malignant_probability,
            'benign_probability': 1 - malignant_probability if config.NUM_CLASSES == 2 else 1 - confidence,
            'raw_prediction': prediction.tolist(),
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(f"API prediction: {result['class_name']} with {confidence:.3f} confidence")
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"API error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/model_info')
def model_info():
    """Display model information"""
    try:
        model_path = config.MODELS_DIR / config.MODEL_NAME
        history_path = config.MODELS_DIR / config.TRAINING_HISTORY_NAME
        
        info = {
            'model_exists': model_path.exists(),
            'model_loaded': model_loaded,
            'model_path': str(model_path),
            'config': {
                'image_size': config.IMAGE_SIZE,
                'batch_size': config.BATCH_SIZE,
                'epochs': config.EPOCHS,
                'learning_rate': config.LEARNING_RATE,
                'num_classes': config.NUM_CLASSES,
                'class_names': config.CLASS_NAMES
            }
        }
        
        # Load training history if available
        if history_path.exists():
            with open(history_path, 'r') as f:
                info['training_history'] = json.load(f)
        
        return render_template('model_info.html', info=info)
        
    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        flash(f'Error loading model information: {str(e)}')
        return redirect(url_for('index'))

@app.route('/train')
def train_page():
    """Training page"""
    return render_template('train.html')

@app.route('/api/train', methods=['POST'])
def api_train():
    """API endpoint to start training"""
    try:
        # This would typically be run in a separate process/thread
        # For demo purposes, we'll just return a message
        return jsonify({
            'message': 'Training functionality would be implemented here',
            'note': 'In production, this would start model training in background'
        })
    except Exception as e:
        logger.error(f"Training error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Internal server error: {error}")
    return render_template('500.html'), 500

@app.before_request
def startup():
    """Initialize application"""
    logger.info("Starting CancerNet Flask Application")
    
    # Create necessary directories
    config.create_directories()
    
    # Try to load model
    load_model()
    
    logger.info("Application startup completed")

def create_app():
    """Application factory"""
    return app

if __name__ == '__main__':
    # Create directories
    config.create_directories()
    
    # Try to load model on startup
    load_model()
    
    # Run the application
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        threaded=True
    )