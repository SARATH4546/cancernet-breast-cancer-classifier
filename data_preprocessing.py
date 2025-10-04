"""
Data Preprocessing Pipeline for IDC Breast Cancer Dataset
Handles dataset download, extraction, and preparation for training
"""

import os
import shutil
import zipfile
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import cv2
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import random
import logging
from config import Config

class IDCDataPreprocessor:
    """
    Preprocessor for IDC (Invasive Ductal Carcinoma) dataset
    Handles data organization, splitting, and preparation
    """
    
    def __init__(self, config=None):
        self.config = config if config else Config()
        self.setup_logging()
        
    def setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=getattr(logging, self.config.LOG_LEVEL),
            format=self.config.LOG_FORMAT
        )
        self.logger = logging.getLogger(__name__)
    
    def parse_filename(self, filename):
        """
        Parse IDC dataset filename to extract metadata
        Format: patientID_idx_x_y_class.png
        Example: 10253_idx5_x1351_y1101_class0.png
        """
        parts = filename.replace('.png', '').split('_')
        if len(parts) >= 5:
            patient_id = f"{parts[0]}_{parts[1]}"
            x_coord = int(parts[2][1:])  # Remove 'x' prefix
            y_coord = int(parts[3][1:])  # Remove 'y' prefix  
            class_label = int(parts[4][-1])  # Get last character after 'class'
            
            return {
                'filename': filename,
                'patient_id': patient_id,
                'x_coord': x_coord,
                'y_coord': y_coord,
                'class_label': class_label,
                'class_name': 'Malignant' if class_label == 1 else 'Benign'
            }
        return None
    
    def analyze_dataset(self, dataset_path):
        """Analyze the IDC dataset and return statistics"""
        self.logger.info("Analyzing IDC dataset...")
        
        dataset_path = Path(dataset_path)
        all_files = []
        
        # Collect all PNG files
        for root, dirs, files in os.walk(dataset_path):
            for file in files:
                if file.endswith('.png'):
                    file_path = Path(root) / file
                    metadata = self.parse_filename(file)
                    if metadata:
                        metadata['file_path'] = str(file_path)
                        all_files.append(metadata)
        
        # Convert to DataFrame for analysis
        df = pd.DataFrame(all_files)
        
        if df.empty:
            self.logger.error("No valid files found in dataset")
            return None
        
        # Generate statistics
        stats = {
            'total_images': len(df),
            'unique_patients': df['patient_id'].nunique(),
            'class_distribution': df['class_label'].value_counts().to_dict(),
            'class_percentage': df['class_label'].value_counts(normalize=True).to_dict(),
            'patients_per_class': df.groupby('class_label')['patient_id'].nunique().to_dict()
        }
        
        self.logger.info(f"Dataset Analysis:")
        self.logger.info(f"Total images: {stats['total_images']}")
        self.logger.info(f"Unique patients: {stats['unique_patients']}")
        self.logger.info(f"Class 0 (Benign): {stats['class_distribution'].get(0, 0)} images")
        self.logger.info(f"Class 1 (Malignant): {stats['class_distribution'].get(1, 0)} images")
        
        return df, stats
    
    def patient_level_split(self, df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """
        Split dataset by patient ID to prevent data leakage
        Ensures same patient doesn't appear in multiple splits
        """
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Split ratios must sum to 1.0")
        
        # Get unique patient IDs
        unique_patients = df['patient_id'].unique()
        
        # Stratify by patient-level class majority
        patient_labels = []
        for patient in unique_patients:
            patient_data = df[df['patient_id'] == patient]
            majority_class = patient_data['class_label'].mode()[0]
            patient_labels.append(majority_class)
        
        # First split: train vs (val + test)
        train_patients, temp_patients, train_labels, temp_labels = train_test_split(
            unique_patients, patient_labels, 
            test_size=(val_ratio + test_ratio),
            stratify=patient_labels,
            random_state=42
        )
        
        # Second split: val vs test
        val_size = val_ratio / (val_ratio + test_ratio)
        val_patients, test_patients = train_test_split(
            temp_patients,
            test_size=(1 - val_size),
            stratify=temp_labels,
            random_state=42
        )
        
        # Create splits based on patient assignment
        train_df = df[df['patient_id'].isin(train_patients)].copy()
        val_df = df[df['patient_id'].isin(val_patients)].copy()
        test_df = df[df['patient_id'].isin(test_patients)].copy()
        
        self.logger.info(f"Patient-level split completed:")
        self.logger.info(f"Train: {len(train_patients)} patients, {len(train_df)} images")
        self.logger.info(f"Validation: {len(val_patients)} patients, {len(val_df)} images")
        self.logger.info(f"Test: {len(test_patients)} patients, {len(test_df)} images")
        
        return train_df, val_df, test_df
    
    def copy_images_to_folders(self, df, destination_path, split_name):
        """Copy images to organized folder structure"""
        destination_path = Path(destination_path)
        
        # Create class folders
        class_0_path = destination_path / "0"  # Benign
        class_1_path = destination_path / "1"  # Malignant
        
        class_0_path.mkdir(parents=True, exist_ok=True)
        class_1_path.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Copying {split_name} images...")
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Copying {split_name}"):
            source_path = Path(row['file_path'])
            class_label = row['class_label']
            
            if class_label == 0:
                dest_path = class_0_path / source_path.name
            else:
                dest_path = class_1_path / source_path.name
            
            try:
                shutil.copy2(source_path, dest_path)
            except Exception as e:
                self.logger.error(f"Error copying {source_path}: {e}")
    
    def verify_image_quality(self, image_path):
        """Verify image can be loaded and has correct properties"""
        try:
            # Try loading with PIL
            with Image.open(image_path) as img:
                if img.size != (50, 50):
                    return False
                if img.mode not in ['RGB', 'L']:
                    return False
            
            # Try loading with OpenCV
            cv_img = cv2.imread(str(image_path))
            if cv_img is None:
                return False
                
            return True
        except Exception:
            return False
    
    def clean_dataset(self, dataset_path):
        """Remove corrupted or invalid images"""
        dataset_path = Path(dataset_path)
        corrupted_files = []
        
        self.logger.info("Checking for corrupted images...")
        
        for root, dirs, files in os.walk(dataset_path):
            for file in tqdm(files, desc="Verifying images"):
                if file.endswith('.png'):
                    file_path = Path(root) / file
                    if not self.verify_image_quality(file_path):
                        corrupted_files.append(file_path)
        
        # Remove corrupted files
        for file_path in corrupted_files:
            try:
                file_path.unlink()
                self.logger.warning(f"Removed corrupted file: {file_path}")
            except Exception as e:
                self.logger.error(f"Error removing {file_path}: {e}")
        
        self.logger.info(f"Dataset cleaning completed. Removed {len(corrupted_files)} corrupted files.")
        
        return len(corrupted_files)
    
    def process_dataset(self, raw_dataset_path, clean_existing=False):
        """
        Main processing pipeline for IDC dataset
        1. Analyze dataset
        2. Clean corrupted images
        3. Split by patient ID
        4. Organize into train/val/test folders
        """
        self.logger.info("Starting IDC dataset processing pipeline...")
        
        raw_dataset_path = Path(raw_dataset_path)
        
        if not raw_dataset_path.exists():
            self.logger.error(f"Dataset path does not exist: {raw_dataset_path}")
            return False
        
        # Clean existing processed data if requested
        if clean_existing and self.config.PROCESSED_DATA_DIR.exists():
            shutil.rmtree(self.config.PROCESSED_DATA_DIR)
            self.logger.info("Removed existing processed data")
        
        # Create directories
        self.config.create_directories()
        
        # Step 1: Clean dataset
        self.clean_dataset(raw_dataset_path)
        
        # Step 2: Analyze dataset
        df, stats = self.analyze_dataset(raw_dataset_path)
        if df is None:
            return False
        
        # Step 3: Patient-level split
        train_df, val_df, test_df = self.patient_level_split(df)
        
        # Step 4: Copy images to organized folders
        self.copy_images_to_folders(train_df, self.config.TRAIN_PATH, "training")
        self.copy_images_to_folders(val_df, self.config.VALIDATION_PATH, "validation")
        self.copy_images_to_folders(test_df, self.config.TEST_PATH, "test")
        
        # Step 5: Save split information
        split_info = {
            'train_patients': train_df['patient_id'].unique().tolist(),
            'val_patients': val_df['patient_id'].unique().tolist(),
            'test_patients': test_df['patient_id'].unique().tolist(),
            'train_images': len(train_df),
            'val_images': len(val_df),
            'test_images': len(test_df),
            'dataset_stats': stats
        }
        
        # Save to JSON
        import json
        with open(self.config.PROCESSED_DATA_DIR / 'split_info.json', 'w') as f:
            json.dump(split_info, f, indent=4)
        
        self.logger.info("Dataset processing completed successfully!")
        self.logger.info(f"Processed data saved to: {self.config.PROCESSED_DATA_DIR}")
        
        return True

def main():
    """Main function for dataset preprocessing"""
    
    # Example usage - modify paths as needed
    print("IDC Dataset Preprocessing Tool")
    print("=" * 50)
    
    # Initialize preprocessor
    preprocessor = IDCDataPreprocessor()
    
    # Ask user for dataset path
    dataset_path = input("Enter path to raw IDC dataset folder: ").strip()
    
    if not dataset_path:
        print("Please provide a valid dataset path")
        return
    
    # Process dataset
    success = preprocessor.process_dataset(
        raw_dataset_path=dataset_path,
        clean_existing=True
    )
    
    if success:
        print("\n✅ Dataset preprocessing completed successfully!")
        print(f"Processed data available at: {preprocessor.config.PROCESSED_DATA_DIR}")
        print("\nNext steps:")
        print("1. Run: python cancernet.py (to train the model)")
        print("2. Run: python app.py (to start the web interface)")
    else:
        print("\n❌ Dataset preprocessing failed. Check logs for details.")

if __name__ == "__main__":
    main()