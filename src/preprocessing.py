import numpy as np
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import json
from typing import List

class DataPreprocessor:
    """
    Preprocess hand gesture data for training
    """
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize the preprocessor
        
        Args:
            data_dir: Directory containing the collected data
        """
        self.data_dir = Path(data_dir)
        self.label_encoder = LabelEncoder()
        self.class_names: List[str] = []
        
    def load_data(self) -> tuple:
        """
        Load and preprocess all collected data
        
        Returns:
            Tuple of (X, y) where X is features and y is labels
        """
        X = []
        y = []
        
        # Get all class directories
        class_dirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
        class_dirs.sort()  # Ensure consistent ordering
        
        # Persist class names in sorted order
        self.class_names = [d.name for d in class_dirs]
        print(f"Found {len(class_dirs)} gesture classes")
        
        for class_idx, class_dir in enumerate(class_dirs):
            class_name = class_dir.name
            print(f"Loading class {class_idx}: {class_name}")
            
            # Get all .npy files in the class directory
            npy_files = list(class_dir.glob("*.npy"))
            print(f"  Found {len(npy_files)} samples")
            
            for npy_file in npy_files:
                try:
                    # Load the landmarks
                    landmarks = np.load(npy_file)
                    
                    # Ensure correct shape (63 features)
                    if landmarks.shape[0] == 63:
                        X.append(landmarks)
                        y.append(class_idx)
                    else:
                        print(f"  Warning: Skipping {npy_file.name} - wrong shape: {landmarks.shape}")
                        
                except Exception as e:
                    print(f"  Error loading {npy_file.name}: {e}")
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"\nTotal samples loaded: {len(X)}")
        print(f"Features shape: {X.shape}")
        print(f"Labels shape: {y.shape}")
        
        return X, y
    
    def split_data(self, X: np.ndarray, y: np.ndarray, 
                   test_size: float = 0.2, val_size: float = 0.2,
                   random_state: int = 42) -> tuple:
        """
        Split data into train, validation, and test sets
        
        Args:
            X: Feature array
            y: Label array
            test_size: Proportion of data for test set
            val_size: Proportion of remaining data for validation set
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Second split: separate validation set from remaining data
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, 
            random_state=random_state, stratify=y_temp
        )
        
        print(f"Data split:")
        print(f"  Training set: {X_train.shape[0]} samples")
        print(f"  Validation set: {X_val.shape[0]} samples")
        print(f"  Test set: {X_test.shape[0]} samples")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def augment_data(self, X: np.ndarray, y: np.ndarray, 
                     augmentation_factor: int = 2) -> tuple:
        """
        Augment training data to improve model robustness
        
        Args:
            X: Feature array
            y: Label array
            augmentation_factor: How many times to augment each sample
            
        Returns:
            Tuple of (X_augmented, y_augmented)
        """
        X_augmented = []
        y_augmented = []
        
        for i in range(len(X)):
            # Add original sample
            X_augmented.append(X[i])
            y_augmented.append(y[i])
            
            # Add augmented samples
            for _ in range(augmentation_factor - 1):
                # Add random noise
                noise = np.random.normal(0, 0.01, X[i].shape)
                augmented_sample = X[i] + noise
                
                # Ensure values stay in reasonable range
                augmented_sample = np.clip(augmented_sample, -1, 1)
                
                X_augmented.append(augmented_sample)
                y_augmented.append(y[i])
        
        X_augmented = np.array(X_augmented)
        y_augmented = np.array(y_augmented)
        
        print(f"Data augmentation completed:")
        print(f"  Original samples: {len(X)}")
        print(f"  Augmented samples: {len(X_augmented)}")
        
        return X_augmented, y_augmented
    
    def analyze_data_distribution(self, y: np.ndarray, save_plot: bool = True):
        """
        Analyze and visualize the distribution of gesture classes
        
        Args:
            y: Label array
            save_plot: Whether to save the plot
        """
        # Count samples per class
        unique, counts = np.unique(y, return_counts=True)
        
        # Use detected class names in the same index order
        class_names = self.class_names if self.class_names else ["fist", "open_palm", "thumbs_up", "peace_sign", "pointing"]
        
        # Create bar plot
        plt.figure(figsize=(10, 6))
        bars = plt.bar(range(len(unique)), counts, color='skyblue', edgecolor='navy')
        
        # Customize plot
        plt.xlabel('Gesture Class')
        plt.ylabel('Number of Samples')
        plt.title('Distribution of Hand Gesture Classes')
        plt.xticks(range(len(unique)), [class_names[i] for i in unique])
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    str(count), ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_plot:
            plot_path = self.data_dir / "data_distribution.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Distribution plot saved to: {plot_path}")
        
        plt.show()
    
    def check_data_quality(self, X: np.ndarray, y: np.ndarray):
        """
        Check the quality of the collected data
        
        Args:
            X: Feature array
            y: Label array
        """
        print("=== Data Quality Check ===")
        
        # Check for missing values
        missing_values = np.isnan(X).sum()
        print(f"Missing values: {missing_values}")
        
        # Check for infinite values
        infinite_values = np.isinf(X).sum()
        print(f"Infinite values: {infinite_values}")
        
        # Check feature ranges
        feature_min = np.min(X, axis=0)
        feature_max = np.max(X, axis=0)
        print(f"Feature ranges:")
        print(f"  Min: {feature_min.min():.4f} to {feature_min.max():.4f}")
        print(f"  Max: {feature_max.min():.4f} to {feature_max.max():.4f}")
        
        # Check for duplicate samples
        unique_samples = np.unique(X, axis=0)
        print(f"Unique samples: {len(unique_samples)} out of {len(X)} total")
        
        # Check class balance
        unique, counts = np.unique(y, return_counts=True)
        print(f"Class distribution:")
        for class_idx, count in zip(unique, counts):
            name = self.class_names[class_idx] if self.class_names and class_idx < len(self.class_names) else str(class_idx)
            print(f"  Class {class_idx} ({name}): {count} samples")
        
        # Calculate class balance ratio
        min_samples = counts.min()
        max_samples = counts.max()
        balance_ratio = min_samples / max_samples
        print(f"Class balance ratio: {balance_ratio:.3f}")
        
        if balance_ratio < 0.5:
            print("Warning: Significant class imbalance detected!")
        elif balance_ratio < 0.8:
            print("Note: Moderate class imbalance detected.")
        else:
            print("Good: Classes are well balanced.")
    
    def save_processed_data(self, X_train: np.ndarray, X_val: np.ndarray, 
                           X_test: np.ndarray, y_train: np.ndarray,
                           y_val: np.ndarray, y_test: np.ndarray,
                           output_dir: str = "processed_data",
                           class_names: List[str] | None = None):
        """
        Save processed data to files
        
        Args:
            X_train, X_val, X_test: Feature arrays
            y_train, y_val, y_test: Label arrays
            output_dir: Directory to save processed data
            class_names: List of class names in index order
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save data
        np.save(output_path / "X_train.npy", X_train)
        np.save(output_path / "X_val.npy", X_val)
        np.save(output_path / "X_test.npy", X_test)
        np.save(output_path / "y_train.npy", y_train)
        np.save(output_path / "y_val.npy", y_val)
        np.save(output_path / "y_test.npy", y_test)
        
        # Save class names mapping
        if class_names is None:
            class_names = self.class_names
        with open(output_path / "class_names.json", "w", encoding="utf-8") as f:
            json.dump(class_names, f, ensure_ascii=False, indent=2)
        print(f"Class names saved to: {output_path / 'class_names.json'}")
        
        print(f"Processed data saved to: {output_path}")
        
        # Save data info
        info = {
            "X_train_shape": X_train.shape,
            "X_val_shape": X_val.shape,
            "X_test_shape": X_test.shape,
            "y_train_shape": y_train.shape,
            "y_val_shape": y_val.shape,
            "y_test_shape": y_test.shape,
            "num_classes": len(np.unique(y_train)),
            "feature_dim": X_train.shape[1]
        }
        
        with open(output_path / "data_info.txt", "w") as f:
            for key, value in info.items():
                f.write(f"{key}: {value}\n")
        
        print("Data info saved to: data_info.txt")

def main():
    """Main function to run data preprocessing"""
    try:
        # Initialize preprocessor
        preprocessor = DataPreprocessor()
        
        # Load data
        print("Loading data...")
        X, y = preprocessor.load_data()
        
        if len(X) == 0:
            print("No data found! Please run data collection first.")
            return
        
        # Check data quality
        preprocessor.check_data_quality(X, y)
        
        # Analyze distribution
        preprocessor.analyze_data_distribution(y)
        
        # Split data
        print("\nSplitting data...")
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
        
        # Augment training data
        print("\nAugmenting training data...")
        X_train_aug, y_train_aug = preprocessor.augment_data(X_train, y_train)
        
        # Save processed data
        print("\nSaving processed data...")
        preprocessor.save_processed_data(
            X_train_aug, X_val, X_test, 
            y_train_aug, y_val, y_test,
            class_names=preprocessor.class_names
        )
        
        print("\nData preprocessing completed successfully!")
        
    except Exception as e:
        print(f"Error during data preprocessing: {e}")

if __name__ == "__main__":
    main()
