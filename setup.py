"""
Setup Script for CancerNet Breast Cancer Classification Project
This script automates the initial setup process
"""

import os
import sys
import subprocess
from pathlib import Path
import platform

def print_header():
    """Print setup header"""
    print("=" * 70)
    print("🚀 CANCERNET SETUP SCRIPT")
    print("Breast Cancer Classification using Deep Learning")
    print("=" * 70)

def check_python_version():
    """Check if Python version is compatible"""
    print("🐍 Checking Python version...")
    
    version = sys.version_info
    if version.major != 3 or version.minor < 8:
        print("❌ Python 3.8+ is required")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    else:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")
        return True

def check_vs_code():
    """Check if VS Code is available"""
    print("💻 Checking VS Code installation...")
    
    try:
        result = subprocess.run(['code', '--version'], capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ VS Code is installed")
            return True
    except FileNotFoundError:
        pass
    
    print("⚠️ VS Code not found. Please install VS Code for the best experience.")
    return False

def create_virtual_environment():
    """Create and setup virtual environment"""
    print("🔧 Setting up virtual environment...")
    
    venv_name = "cancer_env"
    
    try:
        # Create virtual environment
        subprocess.run([sys.executable, '-m', 'venv', venv_name], check=True)
        print(f"✅ Virtual environment '{venv_name}' created")
        
        # Get activation command
        if platform.system() == "Windows":
            activate_cmd = f"{venv_name}\\Scripts\\activate"
            pip_cmd = f"{venv_name}\\Scripts\\pip"
        else:
            activate_cmd = f"source {venv_name}/bin/activate"
            pip_cmd = f"{venv_name}/bin/pip"
        
        print(f"📝 To activate: {activate_cmd}")
        
        # Install requirements
        print("📦 Installing required packages...")
        requirements_file = Path("requirements.txt")
        
        if requirements_file.exists():
            subprocess.run([pip_cmd, 'install', '-r', 'requirements.txt'], check=True)
            print("✅ All packages installed successfully")
        else:
            print("⚠️ requirements.txt not found. Please install packages manually.")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Error setting up virtual environment: {e}")
        return False

def create_project_structure():
    """Create project directory structure"""
    print("📁 Creating project structure...")
    
    # Import config to create directories
    try:
        from config import Config
        config = Config()
        config.create_directories()
        print("✅ Project directories created")
        return True
    except ImportError:
        print("❌ Could not import config. Please ensure config.py exists.")
        return False

def check_required_files():
    """Check if all required files exist"""
    print("📋 Checking required files...")
    
    required_files = [
        "requirements.txt",
        "config.py",
        "cancernet.py",
        "data_preprocessing.py",
        "app.py",
        "train_model.py"
    ]
    
    missing_files = []
    for file in required_files:
        if not Path(file).exists():
            missing_files.append(file)
    
    if missing_files:
        print("❌ Missing files:")
        for file in missing_files:
            print(f"   - {file}")
        return False
    else:
        print("✅ All required files present")
        return True

def check_gpu_support():
    """Check for GPU support"""
    print("🎮 Checking GPU support...")
    
    try:
        import tensorflow as tf
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            print(f"✅ GPU detected: {len(gpus)} GPU(s) available")
            print("   Training will use GPU acceleration")
        else:
            print("⚠️ No GPU detected. Training will use CPU (slower)")
    except ImportError:
        print("⚠️ TensorFlow not installed. Cannot check GPU support.")

def provide_next_steps():
    """Provide next steps to the user"""
    print("\n" + "="*50)
    print("🎯 NEXT STEPS")
    print("="*50)
    
    print("1. 📥 Download Dataset:")
    print("   - Visit: https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images")
    print("   - Download and extract to 'data/raw/' folder")
    print()
    
    print("2. 🔄 Preprocess Data:")
    print("   python data_preprocessing.py")
    print()
    
    print("3. 🧠 Train Model:")
    print("   python train_model.py")
    print()
    
    print("4. 🌐 Start Web App:")
    print("   python app.py")
    print("   Then open: http://localhost:5000")
    print()
    
    print("📚 For detailed instructions, see README.md")

def main():
    """Main setup function"""
    print_header()
    
    success = True
    
    # Check Python version
    if not check_python_version():
        success = False
    
    # Check VS Code (optional)
    check_vs_code()
    
    # Check required files
    if not check_required_files():
        print("\n❌ Setup cannot continue without required files.")
        print("Please ensure all code files are in the project directory.")
        return
    
    # Create virtual environment
    if not create_virtual_environment():
        success = False
    
    # Create project structure
    if not create_project_structure():
        success = False
    
    # Check GPU support
    check_gpu_support()
    
    # Final status
    if success:
        print("\n🎉 Setup completed successfully!")
        provide_next_steps()
    else:
        print("\n❌ Setup completed with errors. Please resolve the issues above.")

if __name__ == "__main__":
    main()