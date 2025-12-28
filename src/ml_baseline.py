# ML Baseline Model
# This module contains the baseline machine learning model implementation

import numpy as np
import pandas as pd
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from pathlib import Path
import pickle


def generate_sample_data(n_samples=1000, n_features=10, random_state=42):
    """
    Generate simple synthetic data for ML training.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    n_features : int
        Number of features
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    df : DataFrame
        Complete feature table with ID, features, and target
    """
    np.random.seed(random_state)
    
    # Generate user IDs (ID passthrough)
    user_ids = np.arange(1, n_samples + 1)
    
    # Generate features
    countries = np.random.choice(['USA', 'UK', 'CA', 'DE', 'FR'], size=n_samples)
    n_orders = np.random.randint(1, 10, size=n_samples)
    avg_amount = np.random.uniform(10, 500, size=n_samples)
    total_amount = n_orders * avg_amount * np.random.uniform(0.8, 1.2, size=n_samples)
    
    # Generate target based on business logic: total_amount > 80
    is_high_value = (total_amount >= 80).astype(int)
    
    # Create complete feature table
    df = pd.DataFrame({
        'user_id': user_ids,
        'country': countries,
        'n_orders': n_orders,
        'avg_amount': avg_amount,
        'total_amount': total_amount,
        'is_high_value': is_high_value
    })
    
    return df


def save_processed_data(df, output_dir='data/processed'):
    """
    Save generated data to CSV files.
    
    Parameters:
    -----------
    df : DataFrame
        Complete feature table with all columns
    output_dir : str
        Directory to save files
    """
    os.makedirs(output_dir, exist_ok=True)
    
    df.to_csv(os.path.join(output_dir, 'features.csv'), index=False)
    
    print(f"✓ Data saved successfully!")
    print(f"  Shape: {df.shape}")
    print(f"  Target (y): is_high_value")
    print(f"  ID passthrough: user_id")
    print(f"  Features (X): country, n_orders, avg_amount, total_amount")
    print(f"\nTarget distribution:")
    print(df['is_high_value'].value_counts())


class MLBaseline:
    """
    Baseline machine learning model for classification tasks.
    """
    
    def __init__(self):
        self.model = LogisticRegression(random_state=42)
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def fit(self, X, y):
        """
        Fit the baseline model.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training features
        y : array-like, shape (n_samples,)
            Training labels
        """
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        return self
    
    def predict(self, X):
        """
        Make predictions on new data.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Features to predict
            
        Returns:
        --------
        predictions : array, shape (n_samples,)
            Predicted labels
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def evaluate(self, X, y):
        """
        Evaluate model performance.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Features
        y : array-like, shape (n_samples,)
            True labels
            
        Returns:
        --------
        metrics : dict
            Dictionary containing accuracy, precision, recall, and f1 scores
        """
        predictions = self.predict(X)
        metrics = {
            'accuracy': accuracy_score(y, predictions),
            'precision': precision_score(y, predictions, average='weighted', zero_division=0),
            'recall': recall_score(y, predictions, average='weighted', zero_division=0),
            'f1': f1_score(y, predictions, average='weighted', zero_division=0)
        }
        return metrics


def make_sample_data(n_samples=1000, n_features=10, seed=42, target='binary'):
    """CLI command to generate sample data"""
    print("Generating sample data...")
    df = generate_sample_data(n_samples=n_samples, n_features=n_features, random_state=seed)
    data_dir = Path(__file__).parent.parent / "data" / "processed"
    save_processed_data(df, output_dir=str(data_dir))
    return df


def train(test_size=0.2):
    """CLI command to train model"""
    print("Loading data...")
    data_dir = Path(__file__).parent.parent / "data" / "processed"
    df = pd.read_csv(os.path.join(data_dir, 'features.csv'))
    
    # Separate features and target
    y = df['is_high_value']
    X = df[['country', 'n_orders', 'avg_amount', 'total_amount']]
    
    # Convert categorical features
    X = pd.get_dummies(X, columns=['country'], drop_first=True)
    
    print("\nTraining baseline model...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    
    model = MLBaseline()
    model.fit(X_train, y_train)
    
    train_metrics = model.evaluate(X_train, y_train)
    test_metrics = model.evaluate(X_test, y_test)
    
    print("\nTraining Metrics:")
    for metric, value in train_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    print("\nTest Metrics:")
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Save model
    models_dir = Path(__file__).parent.parent / "models"
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / "baseline_model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"\n✓ Model saved to {model_path}")
    
    return model, test_metrics


def predict(X):
    """CLI command to make predictions"""
    models_dir = Path(__file__).parent.parent / "models"
    model_path = models_dir / "baseline_model.pkl"
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return model.predict(X)


def cli_main():
    """Main CLI entry point for the application"""
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(
        description="ML Baseline - ML Model Training Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest='command', help='Available commands', required=False)
    
    # make-sample-data command
    make_data_parser = subparsers.add_parser('make-sample-data', help='Generate sample data')
    make_data_parser.add_argument('--n-samples', type=int, default=1000, help='Number of samples (default: 1000)')
    make_data_parser.add_argument('--n-features', type=int, default=10, help='Number of features (default: 10)')
    make_data_parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    make_data_parser.add_argument('--target', type=str, default='binary', help='Target type (default: binary)')
    
    # train command
    train_parser = subparsers.add_parser('train', help='Train the baseline model')
    train_parser.add_argument('--test-size', type=float, default=0.2, help='Test set ratio (default: 0.2)')
    
    # predict command
    predict_parser = subparsers.add_parser('predict', help='Make predictions')
    predict_parser.add_argument('--input', type=str, help='Input data file')
    
    args = parser.parse_args()
    
    if args.command == 'make-sample-data':
        make_sample_data(
            n_samples=args.n_samples,
            n_features=args.n_features,
            seed=args.seed,
            target=args.target
        )
    elif args.command == 'train':
        train(test_size=args.test_size)
    elif args.command == 'predict':
        if args.input:
            X = pd.read_csv(args.input)
            predictions = predict(X)
            print(f"Predictions: {predictions}")
        else:
            print("Error: --input is required for predict command")
    else:
        parser.print_help()


if __name__ == "__main__":
    cli_main()
