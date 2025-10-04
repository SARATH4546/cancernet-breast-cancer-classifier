import os
from pathlib import Path

class Config:
    """Configuration class for the breast cancer classifier project"""
    
    # Base paths
    BASE_DIR = Path(__file__).parent.absolute()
    DATA_DIR = BASE_DIR / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    MODELS_DIR = BASE_DIR / "models"
    SRC_DIR = BASE_DIR / "src"
    LOGS_DIR = BASE_DIR / "logs"
    STATIC_DIR = BASE_DIR / "static"
    TEMPLATES_DIR = BASE_DIR / "templates"
    
    # Dataset paths
    TRAIN_PATH = PROCESSED_DATA_DIR / "train"
    VALIDATION_PATH = PROCESSED_DATA_DIR / "validation"
    TEST_PATH = PROCESSED_DATA_DIR / "test"
    
    # Model parameters
    IMAGE_SIZE = (50, 50)  # Original IDC dataset patch size
    BATCH_SIZE = 32
    EPOCHS = 15
    LEARNING_RATE = 0.001
    VALIDATION_SPLIT = 0.2
    
    # Model architecture
    NUM_CLASSES = 1  # Benign (0) and Malignant (1)
    INPUT_SHAPE = (50, 50, 3)  # Height, Width, Channels
    
    # Training parameters
    EARLY_STOPPING_PATIENCE = 5
    REDUCE_LR_PATIENCE = 3
    REDUCE_LR_FACTOR = 0.5
    
    # Data augmentation parameters
    ROTATION_RANGE = 20
    WIDTH_SHIFT_RANGE = 0.2
    HEIGHT_SHIFT_RANGE = 0.2
    SHEAR_RANGE = 0.2
    ZOOM_RANGE = 0.2
    HORIZONTAL_FLIP = True
    FILL_MODE = 'nearest'
    
    # Model saving
    MODEL_NAME = "cancernet_model.h5"
    MODEL_WEIGHTS_NAME = "cancernet_weights.h5"
    TRAINING_HISTORY_NAME = "training_history.json"
    
    # Class names
    CLASS_NAMES = ['Benign', 'Malignant']
    CLASS_WEIGHTS = {0: 1.0, 1: 1.5}  # Adjust for class imbalance
    
    # Flask app configuration
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    UPLOAD_FOLDER = STATIC_DIR / "uploads"
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
    
    # Logging configuration
    LOG_LEVEL = "INFO"
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Performance thresholds
    MIN_ACCURACY_THRESHOLD = 0.85
    MIN_SENSITIVITY_THRESHOLD = 0.90  # Critical for cancer detection
    MIN_SPECIFICITY_THRESHOLD = 0.85
    
    @staticmethod
    def create_directories():
        """Create all necessary directories"""
        directories = [
            Config.DATA_DIR,
            Config.RAW_DATA_DIR,
            Config.PROCESSED_DATA_DIR,
            Config.TRAIN_PATH,
            Config.VALIDATION_PATH,
            Config.TEST_PATH,
            Config.MODELS_DIR,
            Config.SRC_DIR,
            Config.LOGS_DIR,
            Config.STATIC_DIR,
            Config.TEMPLATES_DIR,
            Config.UPLOAD_FOLDER,
            Config.TRAIN_PATH / "0",
            Config.TRAIN_PATH / "1",
            Config.VALIDATION_PATH / "0",
            Config.VALIDATION_PATH / "1",
            Config.TEST_PATH / "0",
            Config.TEST_PATH / "1"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        
        print("All directories created successfully!")

if __name__ == "__main__":
    # Create directories when config is run directly
    Config.create_directories()