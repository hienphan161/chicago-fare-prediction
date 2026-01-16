#!/usr/bin/env python3
"""
MISSION 3.2: MODEL TRAINING PIPELINE
====================================

Goal: Train at least 3 different model types
Multiple models, one winner.

This script implements a comprehensive model training pipeline with:
- Multiple model types (linear and non-linear)
- MLflow experiment tracking
- Proper train/test/validation split
- Comprehensive metrics tracking
- Model comparison and selection
- Best model persistence
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import json
import joblib
from datetime import datetime
from typing import Dict, List, Tuple, Any

# Machine Learning imports
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor, ExtraTreesRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score, 
    mean_absolute_percentage_error, median_absolute_error
)

# MLflow imports
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    print(" MLflow not available. Install with: pip install mlflow")
    MLFLOW_AVAILABLE = False
MLFLOW_AVAILABLE = False

# XGBoost import (optional)
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    print(" XGBoost not available. Install with: pip install xgboost")
    XGBOOST_AVAILABLE = False

# Configure settings
warnings.filterwarnings('ignore')
plt.style.use('default')

print(" MISSION 3.2: MODEL TRAINING PIPELINE")
print("=" * 60)

class ModelTrainer:
    """
    Comprehensive model training pipeline for Chicago taxi fare prediction.
    
    Features:
    - Multiple model types (linear and non-linear)
    - MLflow experiment tracking
    - Automated hyperparameter tuning
    - Cross-validation
    - Comprehensive metrics
    - Model comparison and selection
    """
    
    def __init__(self, experiment_name="chicago_taxi_fare_prediction", random_state=42):
        """
        Initialize the model training pipeline.
        
        Args:
            experiment_name (str): Name for MLflow experiment
            random_state (int): Random state for reproducibility
        """
        self.experiment_name = experiment_name
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
        self.best_model = None
        self.feature_names = []
        
        # Initialize MLflow
        if MLFLOW_AVAILABLE:
            mlflow.set_experiment(experiment_name)
            print(f" MLflow experiment: {experiment_name}")
        else:
            print(" MLflow not available - metrics will be tracked locally only")
        
        print(f" Random state: {random_state}")
    
    def load_data(self, features_file="reports/chapter3/engineered_features_2021.csv", 
                  metadata_file="reports/chapter3/engineered_features_2021_metadata.json",
                  sample_size=None):
        """
        Load engineered features and prepare for training.
        
        Args:
            features_file (str): Path to engineered features CSV
            metadata_file (str): Path to feature metadata JSON
            sample_size (int): Optional sample size for faster training
            
        Returns:
            tuple: (X, y) feature matrix and target vector
        """
        print("\n Loading engineered features...")
        
        try:
            # Load features
            df = pd.read_csv(features_file)
            
            # Load metadata
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            
            print(f" Loaded {len(df):,} samples with {len(df.columns)-1} features")
            
            # # Optional sampling for faster training
            # if sample_size and len(df) > sample_size:
            #     print(f" Sampling {sample_size:,} rows for faster training...")
            #     df = df.sample(n=sample_size, random_state=self.random_state)
            
            # Separate features and target
            X = df.drop('target', axis=1)
            y = df['target']
            
            self.feature_names = list(X.columns)
            
            print(f" Final dataset: {X.shape[0]:,} samples, {X.shape[1]} features")
            print(f" Target stats: ${y.mean():.2f} +/- ${y.std():.2f}")
            
            return X, y, metadata
            
        except FileNotFoundError as e:
            print(f" Error: {e}")
            print("Please run feature_engineering.py first to generate features")
            return None, None, None
        except Exception as e:
            print(f" Error loading data: {e}")
            return None, None, None
    
    def prepare_data(self, X, y, val_size=0.2):
        """
        Prepare data with train/validation split (no test set).
        
        Args:
            X (pd.DataFrame): Feature matrix
            y (pd.Series): Target vector
            val_size (float): Proportion for validation set
            
        Returns:
            tuple: (X_train, X_val, y_train, y_val, X_train_scaled, X_val_scaled)
        """
        print(f"\n Preparing data splits...")
        
        # Split into train and validation sets
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=val_size, random_state=self.random_state, stratify=None
        )
        
        print(f" Train set: {len(X_train):,} samples ({len(X_train)/len(X)*100:.1f}%)")
        print(f" Validation set: {len(X_val):,} samples ({len(X_val)/len(X)*100:.1f}%)")
        
        # Scale features
        print(f" Scaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # Convert back to DataFrames for easier handling
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        X_val_scaled = pd.DataFrame(X_val_scaled, columns=X_val.columns, index=X_val.index)
        
        return X_train, X_val, y_train, y_val, X_train_scaled, X_val_scaled
    
    def define_models(self):
        """
        Define the model candidates for training.
        
        Returns:
            dict: Dictionary of model name -> (model_instance, use_scaling, param_grid)
        """
        print(f"\n Defining model candidates...")
        
        models = {
            # Linear Models (benefit from scaling)
            'Linear Regression': (
                LinearRegression(),
                True,  # Use scaling
                {}  # No hyperparameters to tune
            ),
            'Ridge Regression': (
                Ridge(random_state=self.random_state),
                True,
                {'alpha': [0.1, 1.0, 10.0, 100.0]}
            ),
            'Lasso Regression': (
                Lasso(random_state=self.random_state, max_iter=2000),
                True,
                {'alpha': [0.001, 0.01, 0.1, 1.0]}
            ),
            'Elastic Net': (
                ElasticNet(random_state=self.random_state, max_iter=2000),
                True,
                {'alpha': [0.01, 0.1, 1.0], 'l1_ratio': [0.1, 0.5, 0.9]}
            ),
            
            # Tree-based Models (don't need scaling)
            'Decision Tree': (
                DecisionTreeRegressor(random_state=self.random_state),
                False,
                {'max_depth': [10, 20, None], 'min_samples_split': [2, 5]}
            ),
            'Random Forest': (
                RandomForestRegressor(n_estimators=100, random_state=self.random_state, n_jobs=-1),
                False,
                {'max_depth': [15, 20, None], 'min_samples_split': [2, 5]}
            ),
            'Extra Trees': (
                ExtraTreesRegressor(n_estimators=100, random_state=self.random_state, n_jobs=-1),
                False,
                {'max_depth': [15, 20, None], 'min_samples_split': [2, 5]}
            ),
            'Gradient Boosting': (
                GradientBoostingRegressor(n_estimators=100, random_state=self.random_state),
                False,
                {'learning_rate': [0.05, 0.1, 0.2], 'max_depth': [3, 5, 7]}
            ),
            'AdaBoost': (
                AdaBoostRegressor(random_state=self.random_state),
                False,
                {'n_estimators': [50, 100], 'learning_rate': [0.5, 1.0, 1.5]}
            ),
            
            # Distance-based Models (benefit from scaling)
            'K-Nearest Neighbors': (
                KNeighborsRegressor(n_jobs=-1),
                True,
                {'n_neighbors': [3, 5, 10], 'weights': ['uniform', 'distance']}
            ),
            
            # # SVM (benefits from scaling, but can be slow)
            # 'Support Vector Machine': (
            #     SVR(),
            #     True,
            #     {'C': [0.1, 1.0, 10.0], 'kernel': ['rbf', 'linear']}
            # ),
            
            # Neural Network (benefits from scaling)
            'Neural Network': (
                MLPRegressor(random_state=self.random_state, max_iter=500),
                True,
                {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'alpha': [0.001, 0.01]}
            )
        }
        
        # Add XGBoost if available
        if XGBOOST_AVAILABLE:
            models['XGBoost'] = (
                xgb.XGBRegressor(random_state=self.random_state, n_jobs=-1),
                False,
                {'n_estimators': [100, 200], 'max_depth': [3, 6], 'learning_rate': [0.1, 0.2]}
            )
        
        print(f" Defined {len(models)} model types")
        return models
    
    def calculate_metrics(self, y_true, y_pred, model_name="Model"):
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            y_true: True target values
            y_pred: Predicted values
            model_name (str): Name of the model for logging
            
        Returns:
            dict: Dictionary of metrics
        """
        metrics = {
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': mean_absolute_percentage_error(y_true, y_pred) * 100,  # Convert to percentage
            'median_ae': median_absolute_error(y_true, y_pred),
            'explained_variance': r2_score(y_true, y_pred),  # Same as R^2
            'mean_residual': np.mean(y_pred - y_true),
            'std_residual': np.std(y_pred - y_true)
        }
        
        # Add custom metrics
        metrics['rmse_normalized'] = metrics['rmse'] / np.mean(y_true)
        metrics['mae_normalized'] = metrics['mae'] / np.mean(y_true)
        
        return metrics
    
    def save_single_model_checkpoint(self, model_name, model, train_metrics, val_metrics, use_scaling):
        """
        Save a single model checkpoint immediately after training.
        
        Args:
            model_name (str): Name of the model
            model: Trained model instance
            train_metrics (dict): Training metrics
            val_metrics (dict): Validation metrics
            use_scaling (bool): Whether the model uses scaling
        """
        # Ensure models directory structure exists
        models_dir = 'models'
        checkpoints_dir = os.path.join(models_dir, 'checkpoints')
        os.makedirs(checkpoints_dir, exist_ok=True)
        
        # Clean model name for filename
        safe_name = model_name.replace(' ', '_').replace('/', '_').lower()
        model_path = os.path.join(checkpoints_dir, f'{safe_name}.pkl')
        
        # Save model
        joblib.dump(model, model_path)
        
        # Save model-specific metadata
        model_metadata = {
            'model_name': model_name,
            'model_type': str(type(model).__name__),
            'timestamp': datetime.now().isoformat(),
            'use_scaling': use_scaling,
            'validation_metrics': val_metrics,
            'train_metrics': train_metrics,
            'model_file': f'{safe_name}.pkl'
        }
        
        metadata_path = os.path.join(checkpoints_dir, f'{safe_name}_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(model_metadata, f, indent=2, default=str)
        
        print(f"    Saved checkpoint: {model_path}")
        print(f"    Saved metadata: {metadata_path}")
    
    def train_single_model(self, model_name, model_config, X_train, X_val, 
                          y_train, y_val, X_train_scaled, X_val_scaled):
        """
        Train a single model with hyperparameter tuning.
        
        Args:
            model_name (str): Name of the model
            model_config (tuple): (model_instance, use_scaling, param_grid)
            Data splits for training and evaluation
            
        Returns:
            dict: Results dictionary with model, metrics, and predictions
        """
        model, use_scaling, param_grid = model_config
        
        print(f"\n Training {model_name}...")
        
        # Choose scaled or unscaled data
        if use_scaling:
            X_tr, X_val_data = X_train_scaled, X_val_scaled
        else:
            X_tr, X_val_data = X_train, X_val
        
        # Start MLflow run
        if MLFLOW_AVAILABLE:
            with mlflow.start_run(run_name=model_name, nested=True):
                return self._train_model_with_mlflow(
                    model_name, model, param_grid, 
                    X_tr, X_val_data, y_train, y_val, use_scaling
                )
        else:
            return self._train_model_without_mlflow(
                model_name, model, param_grid,
                X_tr, X_val_data, y_train, y_val, use_scaling
            )
    
    def _train_model_with_mlflow(self, model_name, model, param_grid, 
                                X_train, X_val, y_train, y_val, use_scaling):
        """Train model with MLflow tracking."""
        # Log model parameters
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("use_scaling", use_scaling)
        mlflow.log_param("features_count", X_train.shape[1])
        mlflow.log_param("train_samples", len(X_train))
        
        # Hyperparameter tuning
        if param_grid:
            print(f"    Hyperparameter tuning with {len(param_grid)} parameters...")
            grid_search = GridSearchCV(
                model, param_grid, cv=3, scoring='neg_mean_squared_error',
                n_jobs=-1, verbose=0
            )
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            
            # Log best parameters
            for param, value in grid_search.best_params_.items():
                mlflow.log_param(f"best_{param}", value)
                
        else:
            print(f"    Training with default parameters...")
            best_model = model
            best_model.fit(X_train, y_train)
        
        # Make predictions
        train_pred = best_model.predict(X_train)
        val_pred = best_model.predict(X_val)
        
        # Calculate metrics
        train_metrics = self.calculate_metrics(y_train, train_pred, f"{model_name}_train")
        val_metrics = self.calculate_metrics(y_val, val_pred, f"{model_name}_val")
        
        # Log metrics to MLflow
        for split, metrics in [("train", train_metrics), ("val", val_metrics)]:
            for metric_name, value in metrics.items():
                mlflow.log_metric(f"{split}_{metric_name}", value)
        
        # Log model
        mlflow.sklearn.log_model(best_model, f"{model_name}_model")
        
        print(f"    Validation R^2: {val_metrics['r2']:.3f}, RMSE: ${val_metrics['rmse']:.2f}")
        
        # Save model checkpoint immediately
        self.save_single_model_checkpoint(model_name, best_model, train_metrics, val_metrics, use_scaling)
        
        return {
            'model': best_model,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'train_predictions': train_pred,
            'val_predictions': val_pred,
            'use_scaling': use_scaling
        }
    
    def _train_model_without_mlflow(self, model_name, model, param_grid,
                                   X_train, X_val, y_train, y_val, use_scaling):
        """Train model without MLflow tracking."""
        # Hyperparameter tuning
        if param_grid:
            print(f"    Hyperparameter tuning...")
            grid_search = GridSearchCV(
                model, param_grid, cv=3, scoring='neg_mean_squared_error',
                n_jobs=-1, verbose=0
            )
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            print(f"    Training with default parameters...")
            best_model = model
            best_model.fit(X_train, y_train)
        
        # Make predictions
        train_pred = best_model.predict(X_train)
        val_pred = best_model.predict(X_val)
        
        # Calculate metrics
        train_metrics = self.calculate_metrics(y_train, train_pred)
        val_metrics = self.calculate_metrics(y_val, val_pred)
        
        print(f"    Validation R^2: {val_metrics['r2']:.3f}, RMSE: ${val_metrics['rmse']:.2f}")
        
        # Save model checkpoint immediately
        self.save_single_model_checkpoint(model_name, best_model, train_metrics, val_metrics, use_scaling)
        
        return {
            'model': best_model,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'train_predictions': train_pred,
            'val_predictions': val_pred,
            'use_scaling': use_scaling
        }
    
    def train_all_models(self, X_train, X_val, y_train, y_val,
                        X_train_scaled, X_val_scaled):
        """
        Train all defined models.
        
        Returns:
            dict: Results for all models
        """
        print(f"\n Training all models...")
        
        models = self.define_models()
        results = {}
        
        if MLFLOW_AVAILABLE:
            with mlflow.start_run(run_name="model_comparison"):
                for model_name, model_config in models.items():
                    try:
                        results[model_name] = self.train_single_model(
                            model_name, model_config, X_train, X_val,
                            y_train, y_val, X_train_scaled, X_val_scaled
                        )
                    except Exception as e:
                        print(f"    Error training {model_name}: {e}")
                        continue
        else:
            for model_name, model_config in models.items():
                try:
                    results[model_name] = self.train_single_model(
                        model_name, model_config, X_train, X_val,
                        y_train, y_val, X_train_scaled, X_val_scaled
                    )
                except Exception as e:
                    print(f"    Error training {model_name}: {e}")
                    continue
        
        self.results = results
        print(f"\n Successfully trained {len(results)} models")
        return results
    
    def compare_models(self, results):
        """
        Compare model performance and select the best one.
        
        Args:
            results (dict): Results from all models
            
        Returns:
            tuple: (best_model_name, comparison_df)
        """
        print(f"\n Comparing model performance...")
        
        # Create comparison dataframe
        comparison_data = []
        for model_name, result in results.items():
            val_metrics = result['val_metrics']
            
            comparison_data.append({
                'Model': model_name,
                'Val_R2': val_metrics['r2'],
                'Val_RMSE': val_metrics['rmse'],
                'Val_MAE': val_metrics['mae'],
                'Val_MAPE': val_metrics['mape'],
                'Val_MedAE': val_metrics['median_ae']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Val_R2', ascending=False)
        
        # Display comparison table
        print("\n MODEL PERFORMANCE COMPARISON")
        print("=" * 100)
        print(comparison_df.round(3).to_string(index=False))
        
        # Select best model based on validation R^2
        best_model_name = comparison_df.iloc[0]['Model']
        self.best_model = {
            'name': best_model_name,
            'model': results[best_model_name]['model'],
            'results': results[best_model_name]
        }
        
        print(f"\n Best Model: {best_model_name}")
        print(f"    Validation R^2: {comparison_df.iloc[0]['Val_R2']:.3f}")
        print(f"    Validation RMSE: ${comparison_df.iloc[0]['Val_RMSE']:.2f}")
        print(f"    Validation MAE: ${comparison_df.iloc[0]['Val_MAE']:.2f}")
        
        return best_model_name, comparison_df
    
    def create_performance_visualizations(self, results):
        """
        Create comprehensive performance visualizations.
        
        Args:
            results (dict): Model results
        """
        print(f"\n Creating performance visualizations...")
        
        # Ensure reports directory exists
        os.makedirs('reports', exist_ok=True)
        
        # 1. Model comparison plot
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # R^2 comparison
        r2_scores = [results[name]['val_metrics']['r2'] for name in results.keys()]
        model_names = list(results.keys())
        
        axes[0,0].barh(model_names, r2_scores)
        axes[0,0].set_xlabel('R^2 Score')
        axes[0,0].set_title('Model Comparison: R^2 Score')
        axes[0,0].set_xlim(0, 1)
        
        # RMSE comparison
        rmse_scores = [results[name]['val_metrics']['rmse'] for name in results.keys()]
        
        axes[0,1].barh(model_names, rmse_scores)
        axes[0,1].set_xlabel('RMSE ($)')
        axes[0,1].set_title('Model Comparison: RMSE')
        
        # MAE comparison
        mae_scores = [results[name]['val_metrics']['mae'] for name in results.keys()]
        
        axes[1,0].barh(model_names, mae_scores)
        axes[1,0].set_xlabel('MAE ($)')
        axes[1,0].set_title('Model Comparison: MAE')
        
        # MAPE comparison
        mape_scores = [results[name]['val_metrics']['mape'] for name in results.keys()]
        
        axes[1,1].barh(model_names, mape_scores)
        axes[1,1].set_xlabel('MAPE (%)')
        axes[1,1].set_title('Model Comparison: MAPE')
        
        plt.tight_layout()
        plt.savefig('reports/chapter3/model_performance_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Feature importance for best model (if available)
        if hasattr(self.best_model['model'], 'feature_importances_'):
            self.plot_feature_importance()
        
        print(f"    Saved visualizations to reports/chapter3/")
    
    def plot_feature_importance(self, top_n=20):
        """Plot feature importance for tree-based models."""
        if not hasattr(self.best_model['model'], 'feature_importances_'):
            return
        
        importance = self.best_model['model'].feature_importances_
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        plt.figure(figsize=(10, 8))
        top_features = feature_importance.head(top_n)
        plt.barh(range(len(top_features)), top_features['importance'].values)
        plt.yticks(range(len(top_features)), top_features['feature'].values)
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} Feature Importances: {self.best_model["name"]}')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('reports/chapter3/best_model_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_models_and_results(self):
        """Save final results, best model, and create model registry."""
        print(f"\n Finalizing model training results...")
        
        # Ensure models directory exists
        models_dir = 'models'  # models from chicago-fare-prediction
        os.makedirs(models_dir, exist_ok=True)
        
        # Create subdirectories for organization
        checkpoints_dir = os.path.join(models_dir, 'checkpoints')
        best_model_dir = os.path.join(models_dir, 'best_model')
        os.makedirs(checkpoints_dir, exist_ok=True)
        os.makedirs(best_model_dir, exist_ok=True)
        
        print(f"    Model checkpoints already saved during training")
        print(f"    Preparing best model for production...")
        
        # Save best model in dedicated directory
        best_model_path = os.path.join(best_model_dir, 'best_model.pkl')
        scaler_path = os.path.join(best_model_dir, 'scaler.pkl')
        
        joblib.dump(self.best_model['model'], best_model_path)
        joblib.dump(self.scaler, scaler_path)
        
        # Save comprehensive results summary
        results_summary = {
            'experiment_info': {
                'timestamp': datetime.now().isoformat(),
                'total_models_trained': len(self.results),
                'models_directory': models_dir,
                'checkpoints_directory': checkpoints_dir,
                'best_model_directory': best_model_dir
            },
            'best_model': {
                'name': self.best_model['name'],
                'file_path': best_model_path,
                'scaler_path': scaler_path,
                'metrics': self.best_model['results']['val_metrics'],
                'use_scaling': self.best_model['results']['use_scaling'],
                'model_type': str(type(self.best_model['model']).__name__)
            },
            'all_models_summary': {},
            'model_checkpoints': []
        }
        
        # Add summary for each model
        for model_name, result in self.results.items():
            safe_name = model_name.replace(' ', '_').replace('/', '_').lower()
            results_summary['all_models_summary'][model_name] = {
                'checkpoint_file': f'{safe_name}.pkl',
                'metadata_file': f'{safe_name}_metadata.json',
                'val_r2': result['val_metrics']['r2'],
                'val_rmse': result['val_metrics']['rmse'],
                'val_mae': result['val_metrics']['mae'],
                'val_mape': result['val_metrics']['mape'],
                'use_scaling': result['use_scaling']
            }
            
            results_summary['model_checkpoints'].append({
                'model_name': model_name,
                'file_path': os.path.join(checkpoints_dir, f'{safe_name}.pkl'),
                'metadata_path': os.path.join(checkpoints_dir, f'{safe_name}_metadata.json')
            })
        
        # Save master results file
        results_path = os.path.join(models_dir, 'training_results.json')
        with open(results_path, 'w') as f:
            json.dump(results_summary, f, indent=2, default=str)
        
        # Also save a copy in reports for backward compatibility
        os.makedirs('reports/chapter3', exist_ok=True)
        with open('reports/chapter3/model_training_results.json', 'w') as f:
            json.dump(results_summary, f, indent=2, default=str)
        
        # Create model registry file
        model_registry = {
            'registry_version': '1.0',
            'last_updated': datetime.now().isoformat(),
            'production_model': {
                'name': self.best_model['name'],
                'version': '1.0',
                'path': best_model_path,
                'scaler_path': scaler_path,
                'performance': self.best_model['results']['val_metrics']
            },
            'available_models': []
        }
        
        for model_name, result in self.results.items():
            safe_name = model_name.replace(' ', '_').replace('/', '_').lower()
            model_registry['available_models'].append({
                'name': model_name,
                'version': '1.0',
                'path': os.path.join(checkpoints_dir, f'{safe_name}.pkl'),
                'performance': result['val_metrics'],
                'status': 'production' if model_name == self.best_model['name'] else 'available'
            })
        
        registry_path = os.path.join(models_dir, 'model_registry.json')
        with open(registry_path, 'w') as f:
            json.dump(model_registry, f, indent=2, default=str)
        
        print(f"\n    All models organized in: {models_dir}")
        print(f"    Model checkpoints: {len(self.results)} files in {checkpoints_dir} (saved during training)")
        print(f"    Best model: {best_model_path}")
        print(f"    Scaler: {scaler_path}")
        print(f"    Results summary: {results_path}")
        print(f"    Model registry: {registry_path}")
        print(f"    Backup results: reports/chapter3/model_training_results.json")
    
    def run_complete_pipeline(self, sample_size=100000):
        """
        Run the complete model training pipeline.
        
        Args:
            sample_size (int): Sample size for faster training (None for full dataset)
            
        Returns:
            dict: Complete results including best model
        """
        print(" Starting complete model training pipeline...")
        print("=" * 60)
        
        # Step 1: Load data
        X, y, metadata = self.load_data(sample_size=sample_size)
        if X is None:
            return None
        
        # Step 2: Prepare data splits
        splits = self.prepare_data(X, y)
        X_train, X_val, y_train, y_val, X_train_scaled, X_val_scaled = splits
        
        # Step 3: Train all models
        results = self.train_all_models(X_train, X_val, y_train, y_val,
                                       X_train_scaled, X_val_scaled)
        
        # Step 4: Compare and select best model
        best_model_name, comparison_df = self.compare_models(results)
        
        # Step 5: Create visualizations
        self.create_performance_visualizations(results)
        
        # Step 6: Save results
        self.save_models_and_results()
        
        # Summary
        print("\n MODEL TRAINING PIPELINE COMPLETED!")
        print("=" * 60)
        print(" Generated Files:")
        print("    Best Model:")
        print("      - models/best_model/best_model.pkl")
        print("      - models/best_model/scaler.pkl")
        print("    All Model Checkpoints (saved during training):")
        print(f"      - models/checkpoints/ ({len(self.results)} models + metadata)")
        print("    Results & Registry:")
        print("      - models/training_results.json")
        print("      - models/model_registry.json")
        print("    Visualizations:")
        print("      - reports/chapter3/model_performance_comparison.png")
        if hasattr(self.best_model['model'], 'feature_importances_'):
            print("      - reports/chapter3/best_model_feature_importance.png")
        
        print(f"\n Best Model Summary:")
        print(f"   - Model: {self.best_model['name']}")
        print(f"   - Validation R^2: {self.best_model['results']['val_metrics']['r2']:.3f}")
        print(f"   - Validation RMSE: ${self.best_model['results']['val_metrics']['rmse']:.2f}")
        print(f"   - Validation MAE: ${self.best_model['results']['val_metrics']['mae']:.2f}")
        print(f"   - Validation MAPE: {self.best_model['results']['val_metrics']['mape']:.1f}%")
        
        print("\n Ready for Mission 3.3: Model Deployment!")
        
        return {
            'best_model': self.best_model,
            'all_results': results,
            'comparison': comparison_df,
            'data_splits': splits
        }

class ModelLoader:
    """
    Utility class to load trained models from the pipelines/models directory.
    """
    
    def __init__(self, models_dir="models"):
        """
        Initialize model loader.
        
        Args:
            models_dir (str): Path to the models directory
        """
        self.models_dir = models_dir
        self.registry_path = os.path.join(models_dir, 'model_registry.json')
        self.results_path = os.path.join(models_dir, 'training_results.json')
    
    def load_model_registry(self):
        """Load the model registry."""
        try:
            with open(self.registry_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f" Model registry not found at: {self.registry_path}")
            return None
    
    def load_best_model(self):
        """
        Load the best (production) model and scaler.
        
        Returns:
            tuple: (model, scaler, metadata) or (None, None, None) if failed
        """
        registry = self.load_model_registry()
        if not registry:
            return None, None, None
        
        try:
            prod_model = registry['production_model']
            
            # Load model and scaler
            model = joblib.load(prod_model['path'])
            scaler = joblib.load(prod_model['scaler_path'])
            
            print(f" Loaded production model: {prod_model['name']}")
            print(f"    Performance: R^2 = {prod_model['performance']['r2']:.3f}")
            
            return model, scaler, prod_model
            
        except Exception as e:
            print(f" Error loading best model: {e}")
            return None, None, None
    
    def load_specific_model(self, model_name):
        """
        Load a specific model by name.
        
        Args:
            model_name (str): Name of the model to load
            
        Returns:
            tuple: (model, metadata) or (None, None) if failed
        """
        registry = self.load_model_registry()
        if not registry:
            return None, None
        
        # Find model in registry
        target_model = None
        for model_info in registry['available_models']:
            if model_info['name'] == model_name:
                target_model = model_info
                break
        
        if not target_model:
            print(f" Model '{model_name}' not found in registry")
            available = [m['name'] for m in registry['available_models']]
            print(f"   Available models: {available}")
            return None, None
        
        try:
            # Load model
            model = joblib.load(target_model['path'])
            
            # Load metadata
            safe_name = model_name.replace(' ', '_').replace('/', '_').lower()
            metadata_path = os.path.join(self.models_dir, 'checkpoints', f'{safe_name}_metadata.json')
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            print(f" Loaded model: {model_name}")
            print(f"    Performance: R^2 = {target_model['performance']['r2']:.3f}")
            
            return model, metadata
            
        except Exception as e:
            print(f" Error loading model '{model_name}': {e}")
            return None, None
    
    def list_available_models(self):
        """List all available models with their performance metrics."""
        registry = self.load_model_registry()
        if not registry:
            return
        
        print("\n AVAILABLE MODELS")
        print("=" * 60)
        
        for model_info in registry['available_models']:
            status_icon = "" if model_info['status'] == 'production' else ""
            print(f"{status_icon} {model_info['name']}")
            print(f"    R^2 Score: {model_info['performance']['r2']:.3f}")
            print(f"    RMSE: ${model_info['performance']['rmse']:.2f}")
            print(f"    Status: {model_info['status']}")
            print()
    
    def get_training_summary(self):
        """Get a summary of the training experiment."""
        try:
            with open(self.results_path, 'r') as f:
                results = json.load(f)
            
            info = results['experiment_info']
            best = results['best_model']
            
            print("\n TRAINING EXPERIMENT SUMMARY")
            print("=" * 60)
            print(f" Training Date: {info['timestamp']}")
            print(f" Models Trained: {info['total_models_trained']}")
            print(f" Best Model: {best['name']} ({best['model_type']})")
            print(f" Best Performance: R^2 = {best['metrics']['r2']:.3f}, RMSE = ${best['metrics']['rmse']:.2f}")
            print(f" Uses Scaling: {best['use_scaling']}")
            
            return results
            
        except Exception as e:
            print(f" Error loading training summary: {e}")
            return None

def main():
    """
    Main function to demonstrate the model training pipeline.
    """
    # Initialize trainer
    trainer = ModelTrainer(experiment_name="chicago_taxi_fare_prediction")
    
    # Run complete pipeline
    results = trainer.run_complete_pipeline(sample_size=100000)  # Use 100k samples for faster demo
    
    if results:
        print(f"\n Training completed successfully!")
        print(f"   - Trained {len(results['all_results'])} models")
        print(f"   - Best model achieves {results['best_model']['results']['val_metrics']['r2']:.1%} accuracy")
        
        # Demonstrate model loading
        print(f"\n Demonstrating model loading...")
        loader = ModelLoader()
        loader.list_available_models()
        loader.get_training_summary()

if __name__ == "__main__":
    main() 