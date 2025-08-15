import numpy as np
import os
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

class FaceGesturePreprocessor:
    """
    Preprocess face gesture data for training
    """
    
    def __init__(self, data_dir: str = "face_data", output_dir: str = "processed_face_data"):
        """
        Initialize the preprocessor
        
        Args:
            data_dir: Directory containing face gesture data
            output_dir: Directory to save processed data
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Face gesture class names
        self.gesture_names = [
            "neutral",         # Class 0
            "smile",           # Class 1
            "frown",           # Class 2
            "wink_left",       # Class 3
            "wink_right",      # Class 4
            "mouth_open"       # Class 5
        ]
        
        # Data storage
        self.X = []
        self.y = []
        self.class_names = []
    
    def load_data(self):
        """Load and preprocess all face gesture data"""
        print("Loading face gesture data...")
        
        for class_idx, class_name in enumerate(self.gesture_names):
            class_dir = self.data_dir / class_name
            
            if not class_dir.exists():
                print(f"Warning: Directory {class_dir} does not exist. Skipping class {class_name}.")
                continue
            
            # Load all samples for this class
            sample_files = list(class_dir.glob("*.npy"))
            print(f"Found {len(sample_files)} samples for class '{class_name}'")
            
            for sample_file in sample_files:
                try:
                    # Load landmarks
                    landmarks = np.load(sample_file)
                    
                    # Handle different landmark counts
                    if landmarks.shape == (478, 3):
                        # Convert 478 landmarks to 468 by removing the last 10
                        landmarks = landmarks[:468, :]
                        print(f"Converted 478 landmarks to 468 for {sample_file}")
                    elif landmarks.shape == (468, 3):
                        # Already correct shape
                        pass
                    else:
                        print(f"Warning: Skipping {sample_file} - incorrect shape {landmarks.shape}")
                        continue
                    
                    # Flatten landmarks for model input
                    flattened_landmarks = landmarks.flatten()
                    
                    self.X.append(flattened_landmarks)
                    self.y.append(class_idx)
                    self.class_names.append(class_name)
                    
                except Exception as e:
                    print(f"Error loading {sample_file}: {e}")
        
        # Convert to numpy arrays
        self.X = np.array(self.X)
        self.y = np.array(self.y)
        
        print(f"Loaded {len(self.X)} total samples")
        print(f"Data shape: {self.X.shape}")
        
        # Print class distribution
        unique, counts = np.unique(self.y, return_counts=True)
        print("\nClass distribution:")
        for class_idx, count in zip(unique, counts):
            print(f"  {self.gesture_names[class_idx]}: {count} samples")
    
    def split_data(self, test_size: float = 0.2, val_size: float = 0.2, random_state: int = 42):
        """
        Split data into train, validation, and test sets
        
        Args:
            test_size: Proportion of data for test set
            val_size: Proportion of remaining data for validation set
            random_state: Random seed for reproducibility
        """
        print("Splitting data into train/validation/test sets...")
        
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
        )
        
        # Second split: separate validation set from remaining data
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, stratify=y_temp
        )
        
        print(f"Train set: {len(X_train)} samples")
        print(f"Validation set: {len(X_val)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def save_processed_data(self, X_train, X_val, X_test, y_train, y_val, y_test):
        """Save processed data to files"""
        print("Saving processed data...")
        
        # Save numpy arrays
        np.save(self.output_dir / "X_train.npy", X_train)
        np.save(self.output_dir / "X_val.npy", X_val)
        np.save(self.output_dir / "X_test.npy", X_test)
        np.save(self.output_dir / "y_train.npy", y_train)
        np.save(self.output_dir / "y_val.npy", y_val)
        np.save(self.output_dir / "y_test.npy", y_test)
        
        # Save class names
        class_info = {
            "class_names": self.gesture_names,
            "num_classes": len(self.gesture_names)
        }
        with open(self.output_dir / "class_names.json", "w") as f:
            json.dump(class_info, f, indent=2)
        
        # Save data info
        info = f"""Face Gesture Dataset Information
=======================

Total samples: {len(self.X)}
Input shape: {self.X.shape[1]} (flattened landmarks)
Number of classes: {len(self.gesture_names)}

Train set: {len(X_train)} samples
Validation set: {len(X_val)} samples
Test set: {len(X_test)} samples

Classes:
"""
        for i, name in enumerate(self.gesture_names):
            train_count = np.sum(y_train == i)
            val_count = np.sum(y_val == i)
            test_count = np.sum(y_test == i)
            info += f"  {i}: {name} (train: {train_count}, val: {val_count}, test: {test_count})\n"
        
        with open(self.output_dir / "data_info.txt", "w") as f:
            f.write(info)
        
        print(f"Processed data saved to {self.output_dir}")
    
    def visualize_data_distribution(self, y_train, y_val, y_test):
        """Create visualization of data distribution"""
        print("Creating data distribution visualization...")
        
        # Count samples per class for each split
        train_counts = [np.sum(y_train == i) for i in range(len(self.gesture_names))]
        val_counts = [np.sum(y_val == i) for i in range(len(self.gesture_names))]
        test_counts = [np.sum(y_test == i) for i in range(len(self.gesture_names))]
        
        # Create bar plot
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(self.gesture_names))
        width = 0.25
        
        ax.bar(x - width, train_counts, width, label='Train', alpha=0.8)
        ax.bar(x, val_counts, width, label='Validation', alpha=0.8)
        ax.bar(x + width, test_counts, width, label='Test', alpha=0.8)
        
        ax.set_xlabel('Face Gesture Classes')
        ax.set_ylabel('Number of Samples')
        ax.set_title('Face Gesture Data Distribution')
        ax.set_xticks(x)
        ax.set_xticklabels(self.gesture_names, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for i, (train, val, test) in enumerate(zip(train_counts, val_counts, test_counts)):
            ax.text(i - width, train + 1, str(train), ha='center', va='bottom')
            ax.text(i, val + 1, str(val), ha='center', va='bottom')
            ax.text(i + width, test + 1, str(test), ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "face_data_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Data distribution plot saved to {self.output_dir / 'face_data_distribution.png'}")
    
    def preprocess_all(self, test_size: float = 0.2, val_size: float = 0.2, random_state: int = 42):
        """Complete preprocessing pipeline"""
        # Load data
        self.load_data()
        
        if len(self.X) == 0:
            print("No data loaded. Please check your data directory.")
            return None
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(
            test_size, val_size, random_state
        )
        
        # Save processed data
        self.save_processed_data(X_train, X_val, X_test, y_train, y_val, y_test)
        
        # Create visualizations
        self.visualize_data_distribution(y_train, y_val, y_test)
        
        print("Face gesture preprocessing completed!")
        
        return {
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test,
            'class_names': self.gesture_names
        }

def main():
    """Main function to run face gesture preprocessing"""
    try:
        preprocessor = FaceGesturePreprocessor()
        data = preprocessor.preprocess_all()
        
        if data:
            print("\nPreprocessing completed successfully!")
            print(f"Processed data saved to: {preprocessor.output_dir}")
        else:
            print("Preprocessing failed. No data was processed.")
            
    except Exception as e:
        print(f"Error during preprocessing: {e}")

if __name__ == "__main__":
    main()
