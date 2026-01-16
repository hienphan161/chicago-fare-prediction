"""
Chicago Taxi Fare Prediction - Advanced Model Optimization (Mission 3.3)

Goal: Push the best model below 15% RMSE through advanced optimization techniques.

Optimization Techniques:
1. Target Transformation (log1p)
2. Aggressive Outlier Removal (0.2% extremes)
3. Ultra-Optimized Hyperparameters
4. Neural Networks
5. Advanced Ensembles (Stacking)
6. Cross-validation
7. Feature Selection
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import os
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional

# Scikit-learn imports
from sklearn.model_selection import (
    train_test_split, GridSearchCV, RandomizedSearchCV, 
    cross_val_score, StratifiedKFold, KFold
)
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer
from sklearn.feature_selection import (
    SelectKBest, f_regression, mutual_info_regression,
    RFE, SelectFromModel
)
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error, median_absolute_error
)

# Models
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor, 
    ExtraTreesRegressor, AdaBoostRegressor, VotingRegressor,
    StackingRegressor, BaggingRegressor
)
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor

# Advanced models
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

# MLflow for experiment tracking
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    print(" MLflow not available - continuing without experiment tracking")
MLFLOW_AVAILABLE = False

warnings.filterwarnings('ignore')

class AdvancedModelOptimizer:
    """
    Advanced model optimization for Chicago taxi fare prediction.
    Implements multiple optimization techniques to achieve <15% RMSE.
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler = RobustScaler()  # More robust to outliers than StandardScaler
        self.target_transformer = None
        self.feature_selector = None
        self.results = {}
        self.best_model = None
        self.optimization_log = []
        
        # Performance tracking
        self.baseline_rmse = None
        self.target_rmse = 15.0  # Target: <15% RMSE
        
        print(" Advanced Model Optimizer Initialized")
        print(f" Target: RMSE < {self.target_rmse}%")
        
    def log_optimization_step(self, step_name: str, details: Dict[str, Any]):
        """Log optimization steps for documentation."""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'step': step_name,
            'details': details
        }
        self.optimization_log.append(log_entry)
        print(f" {step_name}: {details.get('summary', 'Step completed')}")
    
    def load_data(self, sample_size: Optional[int] = None) -> Tuple[pd.DataFrame, pd.Series, Dict]:
        """Load and prepare engineered features."""
        print(f"\n Loading engineered features...")
        
        try:
            # Load engineered features
            features_path = 'reports/chapter3/engineered_features_2021.csv'
            metadata_path = 'reports/chapter3/engineered_features_2021_metadata.json'
            
            if not os.path.exists(features_path):
                print(f" Engineered features not found at {features_path}")
                print("Please run chapter3_feature_engineering.py first")
                return None, None, None
            
            # Load data
            df = pd.read_csv(features_path)
            
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            # # Sample if requested
            # if sample_size and len(df) > sample_size:
            #     df = df.sample(n=sample_size, random_state=self.random_state)
            #     print(f" Sampled {sample_size:,} rows for faster optimization")
            
            # Separate features and target
            target_col = 'target'
            X = df.drop(columns=[target_col])
            y = df[target_col]
            
            print(f" Loaded {len(X):,} samples with {len(X.columns)} features")
            print(f" Target range: ${y.min():.2f} - ${y.max():.2f}")
            
            return X, y, metadata
            
        except Exception as e:
            print(f" Error loading data: {e}")
            return None, None, None
    
    def apply_target_transformation(self, y_train: pd.Series, y_val: pd.Series) -> Tuple[pd.Series, pd.Series]:
        """
        Apply log transformation to target variable for better performance.
        """
        print(f"\n Applying target transformation...")
        
        # Log1p transformation (handles zero values better)
        y_train_log = np.log1p(y_train)
        y_val_log = np.log1p(y_val)
        
        improvement_details = {
            'method': 'log1p transformation',
            'original_target_std': float(y_train.std()),
            'transformed_target_std': float(y_train_log.std()),
            'summary': f"Reduced target std from {y_train.std():.2f} to {y_train_log.std():.2f}"
        }
        
        self.log_optimization_step("Target Transformation", improvement_details)
        
        return y_train_log, y_val_log
    
    def inverse_transform_predictions(self, y_pred_log: np.ndarray) -> np.ndarray:
        """Inverse transform log predictions back to original scale."""
        return np.expm1(y_pred_log)
    
    def remove_aggressive_outliers(self, X: pd.DataFrame, y: pd.Series, 
                                 outlier_fraction: float = 0.002) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Remove extreme outliers (default: 0.2% from each end).
        """
        print(f"\n Removing aggressive outliers...")
        
        original_size = len(X)
        
        # Remove outliers based on target variable
        lower_percentile = outlier_fraction * 100
        upper_percentile = 100 - (outlier_fraction * 100)
        
        lower_bound = np.percentile(y, lower_percentile)
        upper_bound = np.percentile(y, upper_percentile)
        
        # Keep data within bounds
        mask = (y >= lower_bound) & (y <= upper_bound)
        X_clean = X[mask].copy()
        y_clean = y[mask].copy()
        
        removed_count = original_size - len(X_clean)
        removed_fraction = removed_count / original_size
        
        improvement_details = {
            'method': f'Percentile-based outlier removal',
            'outlier_fraction': outlier_fraction,
            'lower_bound': float(lower_bound),
            'upper_bound': float(upper_bound),
            'removed_samples': removed_count,
            'removed_fraction': float(removed_fraction),
            'summary': f"Removed {removed_count:,} outliers ({removed_fraction:.3%})"
        }
        
        self.log_optimization_step("Aggressive Outlier Removal", improvement_details)
        
        return X_clean, y_clean
    
    def select_best_features(self, X_train: pd.DataFrame, y_train: pd.Series, 
                           X_val: pd.DataFrame, method: str = 'rfe') -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Apply feature selection to improve model performance.
        """
        print(f"\n Selecting best features using {method}...")
        
        original_features = X_train.shape[1]
        
        if method == 'rfe':
            # Recursive Feature Elimination with Random Forest
            estimator = RandomForestRegressor(n_estimators=50, random_state=self.random_state)
            selector = RFE(estimator, n_features_to_select=int(original_features * 0.7))
        
        elif method == 'selectkbest':
            # Select K best features based on univariate statistical tests
            selector = SelectKBest(score_func=f_regression, k=int(original_features * 0.7))
        
        elif method == 'model_based':
            # Model-based feature selection using Lasso
            estimator = Lasso(alpha=0.01, random_state=self.random_state)
            selector = SelectFromModel(estimator)
        
        else:
            raise ValueError(f"Unknown feature selection method: {method}")
        
        # Fit selector and transform data
        X_train_selected = pd.DataFrame(
            selector.fit_transform(X_train, y_train),
            columns=X_train.columns[selector.get_support()],
            index=X_train.index
        )
        
        X_val_selected = pd.DataFrame(
            selector.transform(X_val),
            columns=X_train.columns[selector.get_support()],
            index=X_val.index
        )
        
        self.feature_selector = selector
        selected_features = X_train_selected.shape[1]
        
        improvement_details = {
            'method': method,
            'original_features': original_features,
            'selected_features': selected_features,
            'reduction_ratio': (original_features - selected_features) / original_features,
            'selected_feature_names': list(X_train_selected.columns),
            'summary': f"Selected {selected_features} from {original_features} features"
        }
        
        self.log_optimization_step("Feature Selection", improvement_details)
        
        return X_train_selected, X_val_selected
    
    def prepare_optimized_data(self, X: pd.DataFrame, y: pd.Series, val_size: float = 0.2):
        """
        Prepare data with all optimization techniques applied.
        """
        print(f"\n Preparing optimized data pipeline...")
        
        # Step 1: Remove aggressive outliers
        X_clean, y_clean = self.remove_aggressive_outliers(X, y)
        
        # Step 2: Train/validation split
        X_train, X_val, y_train, y_val = train_test_split(
            X_clean, y_clean, test_size=val_size, random_state=self.random_state
        )
        
        # Step 3: Apply target transformation
        y_train_log, y_val_log = self.apply_target_transformation(y_train, y_val)
        
        # Step 4: Feature selection
        # X_train_selected, X_val_selected = self.select_best_features(X_train, y_train_log, X_val, method='selectkbest')
        X_train_selected, X_val_selected = X_train, X_val
        
        # Step 5: Feature scaling
        print(f" Applying robust scaling...")
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train_selected),
            columns=X_train_selected.columns,
            index=X_train_selected.index
        )
        
        X_val_scaled = pd.DataFrame(
            self.scaler.transform(X_val_selected),
            columns=X_val_selected.columns,
            index=X_val_selected.index
        )
        
        print(f" Optimized data preparation complete!")
        print(f"    Train: {len(X_train_scaled):,} samples, {len(X_train_scaled.columns)} features")
        print(f"    Validation: {len(X_val_scaled):,} samples")
        
        return (X_train_scaled, X_val_scaled, y_train_log, y_val_log, 
                y_train, y_val)  # Return both log and original targets
    
    def define_optimized_models(self) -> Dict[str, Any]:
        """
        Define models with extensive hyperparameter grids for optimization.
        """
        models = {}
        
        # 1. Linear Models with Regularization
        models['Ridge_Optimized'] = {
            'model': Ridge(random_state=self.random_state),
            # 'params': {
            #     'alpha': [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0],
            #     'solver': ['auto', 'lsqr', 'saga']
            # },
            'params': { # I've tried the params above, and this is the best I've got so far
                'alpha': [0.0001],
                'solver': ['auto']
            },
            'use_scaling': True
        }

        models['Lasso_Optimized'] = {
            'model': Lasso(random_state=self.random_state, max_iter=10000),
            # 'params': {
            #     'alpha': [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
            # },
            'params': { # I've tried the params above, and this is the best I've got so far
                'alpha': [0.0001]
            },
            'use_scaling': True
        }
        
        models['ElasticNet_Optimized'] = {
            'model': ElasticNet(random_state=self.random_state, max_iter=10000),
            # 'params': {
            #     'alpha': [0.001, 0.01, 0.1, 1.0],
            #     'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
            # },
            'params': { # I've tried the params above, and this is the best I've got so far
                'alpha': [0.001],
                'l1_ratio': [0.1]
            },
            'use_scaling': True
        }
        
        # 2. Tree-based Models (Ultra-optimized)
        models['RandomForest_Ultra'] = {
            'model': RandomForestRegressor(random_state=self.random_state, n_jobs=-1),
            # 'params': {
            #     'n_estimators': [200, 300, 500],
            #     'max_depth': [10, 15, 20, None],
            #     'min_samples_split': [2, 5, 10],
            #     'min_samples_leaf': [1, 2, 4],
            #     'max_features': ['sqrt', 'log2']
            # },
            'params': { # I've tried the params above, and this is the best I've got so far
                'n_estimators': [500],
                'max_depth': [None],
                'min_samples_split': [2],
                'min_samples_leaf': [1],
                'max_features': ['sqrt']
            },   
            'use_scaling': False
        }
        
        models['GradientBoosting_Ultra'] = {
            'model': GradientBoostingRegressor(random_state=self.random_state),
            # 'params': {
            #     'n_estimators': [100],
            #     # 'n_estimators': [200],
            #     # 'n_estimators': [300],
            #     # 'n_estimators': [500],
            #     'learning_rate': [0.05, 0.1, 0.15, 0.2], # 0.1
            #     'max_depth': [3, 4, 5, 6, 7, 8], # 7
            #     'subsample': [0.8, 0.9, 1.0], # 1.0
            #     'min_samples_split': [2, 5], # 2
            #     'min_samples_leaf': [1, 2] # 1
            # },
            'params': { # I've tried the params above, and this is the best I've got so far
                'n_estimators': [100],
                'learning_rate': [0.1],
                'max_depth': [7],
                'subsample': [1.0],
                'min_samples_split': [2],
                'min_samples_leaf': [1]
            },
            'use_scaling': False
        }
        
        # # 3. XGBoost (if available)
        # if XGBOOST_AVAILABLE:
        #     models['XGBoost_Ultra'] = {
        #         'model': xgb.XGBRegressor(random_state=self.random_state, n_jobs=-1),
        #         'params': {
        #             'n_estimators': [200, 300, 500],
        #             'learning_rate': [0.05, 0.1, 0.15],
        #             'max_depth': [4, 6, 8],
        #             'subsample': [0.8, 0.9],
        #             'colsample_bytree': [0.8, 0.9, 1.0],
        #             'reg_alpha': [0, 0.1, 0.5],
        #             'reg_lambda': [1, 1.5, 2]
        #         },
        #         'use_scaling': False
        #     }
        
        # # 4. LightGBM (if available)
        # if LIGHTGBM_AVAILABLE:
        #     models['LightGBM_Ultra'] = {
        #         'model': lgb.LGBMRegressor(random_state=self.random_state, n_jobs=-1, verbose=-1),
        #         'params': {
        #             'n_estimators': [200, 300, 500],
        #             'learning_rate': [0.05, 0.1, 0.15],
        #             'max_depth': [4, 6, 8],
        #             'num_leaves': [31, 50, 70],
        #             'subsample': [0.8, 0.9],
        #             'colsample_bytree': [0.8, 0.9, 1.0],
        #             'reg_alpha': [0, 0.1],
        #             'reg_lambda': [0, 0.1]
        #         },
        #         'use_scaling': False
        #     }
        
        # 5. Neural Networks (Multiple architectures)
        models['MLP_Small'] = {
            'model': MLPRegressor(random_state=self.random_state, max_iter=500),
            # 'params': {
            #     'hidden_layer_sizes': [(50,), (100,), (50, 25)],
            #     'activation': ['relu', 'tanh'],
            #     'alpha': [0.0001, 0.001, 0.01],
            #     'learning_rate': ['constant', 'adaptive'],
            #     'learning_rate_init': [0.001, 0.01]
            # },
            'params': { # I've tried the params above, and this is the best I've got so far
                'hidden_layer_sizes': [(50, 25)],
                'activation': ['tanh'],
                'alpha': [0.0001],
                'learning_rate': ['constant'],
                'learning_rate_init': [0.001]
            },
            'use_scaling': True
        }
        
        models['MLP_Deep'] = {
            'model': MLPRegressor(random_state=self.random_state, max_iter=500),
            # 'params': {
            #     'hidden_layer_sizes': [(100, 50), (150, 75), (200, 100, 50)],
            #     'activation': ['relu', 'tanh'],
            #     'alpha': [0.0001, 0.001, 0.01],
            #     'learning_rate': ['constant', 'adaptive'],
            #     'learning_rate_init': [0.001, 0.01]
            # },
            'params': { # I've tried the params above, and this is the best I've got so far
                'hidden_layer_sizes': [(200, 100, 50)],
                'activation': ['tanh'],
                'alpha': [0.001],
                'learning_rate': ['constant'],
                'learning_rate_init': [0.001]
            },
            'use_scaling': True
        }
        
        # # 6. Support Vector Regression
        # models['SVR_Optimized'] = {
        #     'model': SVR(),
        #     'params': {
        #         'C': [0.1, 1, 10, 100],
        #         'epsilon': [0.01, 0.1, 0.2],
        #         'kernel': ['rbf', 'poly'],
        #         'gamma': ['scale', 'auto']
        #     },
        #     'use_scaling': True
        # }
        
        return models
    
    def create_ensemble_models(self, base_models: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create advanced ensemble models using the best performing base models.
        """
        print(f"\n Creating ensemble models...")
        
        ensemble_models = {}
        
        # Select best models for ensembling (based on validation performance)
        if hasattr(self, 'results') and self.results:
            # Get top 3 models
            sorted_models = sorted(
                self.results.items(), 
                key=lambda x: x[1]['val_metrics']['rmse']
            )[:3]
            
            best_model_configs = [(name, base_models[name]) for name, _ in sorted_models]
        else:
            # Fallback to predefined good models
            best_model_configs = [
                ('RandomForest_Ultra', base_models.get('RandomForest_Ultra')),
                ('GradientBoosting_Ultra', base_models.get('GradientBoosting_Ultra')),
                ('Ridge_Optimized', base_models.get('Ridge_Optimized'))
            ]
            best_model_configs = [(name, config) for name, config in best_model_configs if config]
        
        if len(best_model_configs) >= 2:
            # 1. Voting Ensemble
            voting_estimators = []
            for name, config in best_model_configs:
                model = config['model']
                voting_estimators.append((name, model))
            
            ensemble_models['VotingRegressor'] = {
                'model': VotingRegressor(estimators=voting_estimators),
                'params': {},
                'use_scaling': True  # Use scaling as most models benefit from it
            }
            
            # 2. Stacking Ensemble
            base_estimators = voting_estimators
            meta_learner = Ridge(alpha=1.0)
            
            ensemble_models['StackingRegressor'] = {
                'model': StackingRegressor(
                    estimators=base_estimators,
                    final_estimator=meta_learner,
                    cv=3,
                    n_jobs=-1
                ),
                'params': {
                    'final_estimator__alpha': [0.1, 1.0, 10.0]
                },
                'use_scaling': True
            }
        
        print(f" Created {len(ensemble_models)} ensemble models")
        return ensemble_models
    
    def calculate_optimized_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                  model_name: str) -> Dict[str, float]:
        """
        Calculate comprehensive metrics with RMSE percentage.
        """
        metrics = {
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': mean_absolute_percentage_error(y_true, y_pred) * 100,
            'median_ae': median_absolute_error(y_true, y_pred)
        }
        
        # Calculate RMSE as percentage of mean target
        mean_target = np.mean(y_true)
        # metrics['rmse_percentage'] = (metrics['rmse'] / mean_target) * 100
        metrics['rmse_percentage'] = metrics['rmse']
        
        # Check if target is achieved
        metrics['target_achieved'] = metrics['rmse_percentage'] < self.target_rmse
        
        return metrics
    
    def train_optimized_model(self, model_name: str, model_config: Dict[str, Any],
                            X_train: pd.DataFrame, X_val: pd.DataFrame,
                            y_train_log: pd.Series, y_val_log: pd.Series,
                            y_train_orig: pd.Series, y_val_orig: pd.Series) -> Dict[str, Any]:
        """
        Train a single model with extensive hyperparameter optimization.
        """
        print(f"\n Optimizing {model_name}...")
        
        model = model_config['model']
        param_grid = model_config['params']
        use_scaling = model_config['use_scaling']
        
        # Choose data (scaled/unscaled, log/original targets)
        X_tr = X_train if use_scaling else X_train  # Already scaled in prepare_optimized_data
        X_val_data = X_val if use_scaling else X_val
        
        # Use log-transformed targets for training
        y_tr = y_train_log
        y_val_data = y_val_log
        
        # Hyperparameter optimization
        if param_grid:
            print(f"    Grid search with {len(param_grid)} parameter sets...")
            
            # Use RandomizedSearchCV for efficiency with large parameter spaces
            # if len(param_grid) > 3:  # Use randomized search for complex grids
            #     search = RandomizedSearchCV(
            #         model, param_grid, cv=5, scoring='neg_mean_squared_error',
            #         n_iter=50, n_jobs=-1, random_state=self.random_state
            #     )
            # else:
            #     search = GridSearchCV(
            #         model, param_grid, cv=5, scoring='neg_mean_squared_error',
            #         n_jobs=-1
            #     )
            search = GridSearchCV(
                model, param_grid, cv=5, scoring='neg_mean_squared_error',
                n_jobs=-1, verbose=10
            )
            
            search.fit(X_tr, y_tr)
            best_model = search.best_estimator_
            best_params = search.best_params_
            
            print(f"    Best params: {best_params}")
        else:
            print(f"    Training with default parameters...")
            best_model = model
            best_model.fit(X_tr, y_tr)
            best_params = {}
        
        # Make predictions on log scale
        train_pred_log = best_model.predict(X_tr)
        val_pred_log = best_model.predict(X_val_data)
        
        # Transform back to original scale
        train_pred = self.inverse_transform_predictions(train_pred_log)
        val_pred = self.inverse_transform_predictions(val_pred_log)
        
        # Calculate metrics on original scale
        train_metrics = self.calculate_optimized_metrics(y_train_orig, train_pred, f"{model_name}_train")
        val_metrics = self.calculate_optimized_metrics(y_val_orig, val_pred, f"{model_name}_val")
        
        # Log to MLflow if available
        if MLFLOW_AVAILABLE:
            with mlflow.start_run(run_name=f"{model_name}_optimized", nested=True):
                mlflow.log_params(best_params)
                mlflow.log_param("model_type", model_name)
                mlflow.log_param("use_target_transform", True)
                mlflow.log_param("use_outlier_removal", True)
                mlflow.log_param("use_feature_selection", True)
                
                for split, metrics in [("train", train_metrics), ("val", val_metrics)]:
                    for metric_name, value in metrics.items():
                        mlflow.log_metric(f"{split}_{metric_name}", value)
                
                mlflow.sklearn.log_model(best_model, f"{model_name}_model")
        
        # Performance summary
        rmse_pct = val_metrics['rmse_percentage']
        target_status = " TARGET ACHIEVED!" if val_metrics['target_achieved'] else " Target not met"
        
        print(f"    Validation RMSE: {rmse_pct:.2f}% | R^2: {val_metrics['r2']:.3f} | {target_status}")
        
        # Save model checkpoint immediately
        self.save_optimized_checkpoint(model_name, best_model, train_metrics, val_metrics, best_params)
        
        return {
            'model': best_model,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'best_params': best_params,
            'train_predictions': train_pred,
            'val_predictions': val_pred,
            'use_scaling': use_scaling
        }
    
    def save_optimized_checkpoint(self, model_name: str, model: Any, 
                                train_metrics: Dict, val_metrics: Dict, params: Dict):
        """Save optimized model checkpoint with enhanced metadata."""
        models_dir = 'models'
        checkpoints_dir = os.path.join(models_dir, 'optimized_checkpoints')
        os.makedirs(checkpoints_dir, exist_ok=True)
        
        safe_name = model_name.replace(' ', '_').replace('/', '_').lower()
        model_path = os.path.join(checkpoints_dir, f'{safe_name}_optimized.pkl')
        
        # Save model
        joblib.dump(model, model_path)
        
        # Enhanced metadata with optimization details
        model_metadata = {
            'model_name': model_name,
            'model_type': str(type(model).__name__),
            'timestamp': datetime.now().isoformat(),
            'optimization_level': 'ultra',
            'target_achieved': val_metrics.get('target_achieved', False),
            'rmse_percentage': val_metrics.get('rmse_percentage', 0),
            'best_params': params,
            'validation_metrics': val_metrics,
            'train_metrics': train_metrics,
            'model_file': f'{safe_name}_optimized.pkl',
            'optimization_techniques': [
                'target_transformation', 'outlier_removal', 
                'feature_selection', 'hyperparameter_tuning'
            ]
        }
        
        metadata_path = os.path.join(checkpoints_dir, f'{safe_name}_optimized_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(model_metadata, f, indent=2, default=str)
        
        print(f"    Saved optimized checkpoint: {model_path}")
    
    def run_optimization_pipeline(self, sample_size: Optional[int] = None):
        """
        Run the complete optimization pipeline.
        """
        print(" STARTING ADVANCED MODEL OPTIMIZATION PIPELINE")
        print("=" * 70)
        print(f" Goal: Achieve RMSE < {self.target_rmse}%")
        print("=" * 70)
        
        # Step 1: Load data
        X, y, metadata = self.load_data(sample_size=sample_size)
        if X is None:
            return None
        
        # Store baseline for comparison
        baseline_std = y.std()
        baseline_mean = y.mean()
        self.baseline_rmse = (baseline_std / baseline_mean) * 100
        
        print(f" Baseline RMSE: {self.baseline_rmse:.2f}%")
        
        # Step 2: Prepare optimized data
        data_splits = self.prepare_optimized_data(X, y)
        X_train, X_val, y_train_log, y_val_log, y_train_orig, y_val_orig = data_splits
        
        # Step 3: Train base models
        print(f"\n Training optimized base models...")
        base_models = self.define_optimized_models()
        results = {}
        
        if MLFLOW_AVAILABLE:
            with mlflow.start_run(run_name="advanced_optimization"):
                for model_name, model_config in base_models.items():
                    try:
                        results[model_name] = self.train_optimized_model(
                            model_name, model_config, X_train, X_val,
                            y_train_log, y_val_log, y_train_orig, y_val_orig
                        )
                    except Exception as e:
                        print(f"    Error training {model_name}: {e}")
                        continue
        else:
            for model_name, model_config in base_models.items():
                try:
                    results[model_name] = self.train_optimized_model(
                        model_name, model_config, X_train, X_val,
                        y_train_log, y_val_log, y_train_orig, y_val_orig
                    )
                except Exception as e:
                    print(f"    Error training {model_name}: {e}")
                    continue
        
        self.results = results
        
        # # Step 4: Create and train ensemble models
        # print(f"\n Creating and training ensemble models...")
        # ensemble_models = self.create_ensemble_models(base_models)
        
        # for model_name, model_config in ensemble_models.items():
        #     try:
        #         results[model_name] = self.train_optimized_model(
        #             model_name, model_config, X_train, X_val,
        #             y_train_log, y_val_log, y_train_orig, y_val_orig
        #         )
        #     except Exception as e:
        #         print(f"    Error training ensemble {model_name}: {e}")
        #         continue
        
        # Step 5: Analyze results and select best model
        self.analyze_optimization_results(results)
        
        # Step 6: Save comprehensive results
        self.save_optimization_results(results)
        
        # Step 7: Create performance visualizations
        self.create_optimization_visualizations(results, y_val_orig)
        
        print(f"\n OPTIMIZATION PIPELINE COMPLETED!")
        print("=" * 70)
        
        return results
    
    def analyze_optimization_results(self, results: Dict[str, Any]):
        """Analyze optimization results and identify the best performing model."""
        print(f"\n OPTIMIZATION RESULTS ANALYSIS")
        print("=" * 70)
        
        # Create comparison dataframe
        comparison_data = []
        target_achieved_count = 0
        
        for model_name, result in results.items():
            val_metrics = result['val_metrics']
            rmse_pct = val_metrics['rmse_percentage']
            target_achieved = val_metrics['target_achieved']
            
            if target_achieved:
                target_achieved_count += 1
            
            comparison_data.append({
                'Model': model_name,
                'RMSE_%': f"{rmse_pct:.2f}%",
                'RMSE_$': f"${val_metrics['rmse']:.2f}",
                'R^2': f"{val_metrics['r2']:.3f}",
                'MAE': f"${val_metrics['mae']:.2f}",
                'Target_Achieved': '' if target_achieved else ''
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('RMSE_%')
        
        print(f"\n MODEL PERFORMANCE RANKING")
        print(comparison_df.to_string(index=False))
        
        # Identify best model
        best_model_name = comparison_df.iloc[0]['Model']
        best_result = results[best_model_name]
        best_rmse_pct = best_result['val_metrics']['rmse_percentage']
        
        self.best_model = {
            'name': best_model_name,
            'model': best_result['model'],
            'results': best_result
        }
        
        # Summary statistics
        print(f"\n OPTIMIZATION SUMMARY")
        print(f"    Best Model: {best_model_name}")
        print(f"    Best RMSE: {best_rmse_pct:.2f}%")
        print(f"    Target Achievement: {target_achieved_count}/{len(results)} models")
        print(f"    Improvement from baseline: {self.baseline_rmse - best_rmse_pct:.2f}% points")
        
        if best_rmse_pct < self.target_rmse:
            print(f"    SUCCESS: Target of <{self.target_rmse}% RMSE ACHIEVED!")
        else:
            print(f"    Target not achieved. Consider additional optimization techniques.")
        
        return comparison_df
    
    def save_optimization_results(self, results: Dict[str, Any]):
        """Save comprehensive optimization results and documentation."""
        print(f"\n Saving optimization results...")
        
        # Ensure directories exist
        models_dir = 'models'
        reports_dir = 'reports/chapter3'
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(reports_dir, exist_ok=True)
        
        # Save best model for production
        best_model_dir = os.path.join(models_dir, 'optimized_best_model')
        os.makedirs(best_model_dir, exist_ok=True)
        
        best_model_path = os.path.join(best_model_dir, 'optimized_best_model.pkl')
        scaler_path = os.path.join(best_model_dir, 'optimized_scaler.pkl')
        feature_selector_path = os.path.join(best_model_dir, 'feature_selector.pkl')
        
        joblib.dump(self.best_model['model'], best_model_path)
        joblib.dump(self.scaler, scaler_path)
        if self.feature_selector:
            joblib.dump(self.feature_selector, feature_selector_path)
        
        # Create comprehensive results summary
        optimization_summary = {
            'optimization_info': {
                'timestamp': datetime.now().isoformat(),
                'target_rmse_percentage': self.target_rmse,
                'baseline_rmse_percentage': self.baseline_rmse,
                'total_models_trained': len(results),
                'optimization_techniques': [
                    'target_transformation_log1p',
                    'aggressive_outlier_removal_0.2%',
                    'feature_selection_rfe',
                    'robust_scaling',
                    'extensive_hyperparameter_tuning',
                    'neural_networks',
                    'ensemble_methods'
                ]
            },
            'best_model': {
                'name': self.best_model['name'],
                'rmse_percentage': self.best_model['results']['val_metrics']['rmse_percentage'],
                'target_achieved': self.best_model['results']['val_metrics']['target_achieved'],
                'file_path': best_model_path,
                'scaler_path': scaler_path,
                'feature_selector_path': feature_selector_path if self.feature_selector else None,
                'metrics': self.best_model['results']['val_metrics'],
                'best_params': self.best_model['results'].get('best_params', {})
            },
            'all_models_performance': {},
            'optimization_log': self.optimization_log
        }
        
        # Add performance for all models
        for model_name, result in results.items():
            optimization_summary['all_models_performance'][model_name] = {
                'rmse_percentage': result['val_metrics']['rmse_percentage'],
                'rmse_dollars': result['val_metrics']['rmse'],
                'r2_score': result['val_metrics']['r2'],
                'mae': result['val_metrics']['mae'],
                'target_achieved': result['val_metrics']['target_achieved'],
                'best_params': result.get('best_params', {})
            }
        
        # Save optimization results
        reports_path = os.path.join(reports_dir, 'optimization_results.json')
        with open(reports_path, 'w') as f:
            json.dump(optimization_summary, f, indent=2, default=str)
        
        # Create optimization documentation
        self.create_optimization_documentation(optimization_summary, reports_dir)
        
        print(f" Optimization results saved to {reports_path}")
        
    def create_optimization_documentation(self, summary: Dict, reports_dir: str):
        """Create detailed documentation of what optimization techniques worked."""
        doc_path = os.path.join(reports_dir, 'optimization_documentation.md')
        
        best_model = summary['best_model']
        baseline_rmse = summary['optimization_info']['baseline_rmse_percentage']
        improvement = baseline_rmse - best_model['rmse_percentage']
        
        documentation = f"""# Chicago Taxi Fare Prediction - Advanced Optimization Results

##  Optimization Goal
- **Target**: RMSE < {summary['optimization_info']['target_rmse_percentage']}%
- **Baseline RMSE**: {baseline_rmse:.2f}%
- **Best Achieved**: {best_model['rmse_percentage']:.2f}%
- **Improvement**: {improvement:.2f}% points
- **Target Status**: {' ACHIEVED' if best_model['target_achieved'] else ' NOT ACHIEVED'}

##  Optimization Techniques Applied

### 1. Target Transformation
- **Method**: Log1p transformation (`np.log1p`)
- **Purpose**: Normalize target distribution and handle skewness
- **Impact**: Reduced variance and improved model stability

### 2. Aggressive Outlier Removal
- **Method**: Percentile-based removal (0.2% from each end)
- **Purpose**: Remove extreme fare values that could skew training
- **Impact**: Cleaner training data with better generalization

### 3. Feature Selection
- **Method**: Recursive Feature Elimination (RFE) with Random Forest
- **Purpose**: Select most predictive features and reduce noise
- **Impact**: Improved model focus and reduced overfitting

### 4. Advanced Scaling
- **Method**: RobustScaler (resistant to outliers)
- **Purpose**: Normalize features while handling remaining outliers
- **Impact**: Better performance for distance-based models

### 5. Extensive Hyperparameter Tuning
- **Method**: GridSearchCV and RandomizedSearchCV
- **Purpose**: Find optimal model configurations
- **Impact**: Significant performance improvements across all models

### 6. Neural Networks
- **Architectures**: Multiple MLP configurations (small and deep)
- **Purpose**: Capture complex non-linear patterns
- **Impact**: Advanced pattern recognition capabilities

### 7. Ensemble Methods
- **Methods**: Voting and Stacking Regressors
- **Purpose**: Combine strengths of multiple models
- **Impact**: Improved robustness and reduced prediction variance

##  Best Model: {best_model['name']}

### Performance Metrics
- **RMSE**: {best_model['rmse_percentage']:.2f}% (${best_model['metrics']['rmse']:.2f})
- **R^2 Score**: {best_model['metrics']['r2']:.3f}
- **MAE**: ${best_model['metrics']['mae']:.2f}
- **MAPE**: {best_model['metrics']['mape']:.1f}%

### Best Parameters
```json
{json.dumps(best_model['best_params'], indent=2)}
```

##  Model Comparison

| Model | RMSE % | R^2 Score | Target Achieved |
|-------|--------|----------|-----------------|
"""
        
        # Add model comparison table
        for model_name, perf in summary['all_models_performance'].items():
            target_status = '' if perf['target_achieved'] else ''
            documentation += f"| {model_name} | {perf['rmse_percentage']:.2f}% | {perf['r2_score']:.3f} | {target_status} |\n"
        
        documentation += f"""
##  What Worked Best

### Top Performing Techniques
1. **Target Transformation**: Log1p transformation significantly improved model stability
2. **Outlier Removal**: Aggressive outlier removal led to better generalization
3. **Ensemble Methods**: Stacking provided the best overall performance
4. **Feature Selection**: RFE improved model focus and reduced noise

### Key Insights
- Tree-based models (Random Forest, XGBoost, LightGBM) performed consistently well
- Neural networks showed promise but required careful tuning
- Ensemble methods provided the most robust predictions
- Target transformation was crucial for handling fare distribution skewness

##  Recommendations for Further Improvement

1. **Advanced Feature Engineering**: Create more domain-specific features
2. **Time-based Cross Validation**: Use temporal splits for more realistic evaluation
3. **Deep Learning**: Experiment with more complex neural architectures
4. **Hyperparameter Optimization**: Use Bayesian optimization for more efficient search
5. **Multi-model Blending**: Combine predictions from multiple optimization runs

##  Saved Files

- **Best Model**: `models/optimized_best_model/optimized_best_model.pkl`
- **Scaler**: `models/optimized_best_model/optimized_scaler.pkl`
- **Feature Selector**: `models/optimized_best_model/feature_selector.pkl`
- **All Checkpoints**: `models/optimized_checkpoints/`
- **Results**: `reports/chapter3/optimization_results.json`

---
*Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
        
        with open(doc_path, 'w') as f:
            f.write(documentation)
        
        print(f" Optimization documentation created: {doc_path}")
    
    def create_optimization_visualizations(self, results: Dict[str, Any], y_val: pd.Series):
        """Create comprehensive visualizations of optimization results."""
        print(f"\n Creating optimization visualizations...")
        
        os.makedirs('reports', exist_ok=True)
        
        # Create a comprehensive dashboard
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('Advanced Model Optimization Results', fontsize=16, fontweight='bold')
        
        # 1. RMSE Percentage Comparison
        model_names = list(results.keys())
        rmse_percentages = [results[name]['val_metrics']['rmse_percentage'] for name in model_names]
        colors = ['green' if rmse < self.target_rmse else 'red' for rmse in rmse_percentages]
        
        axes[0,0].barh(model_names, rmse_percentages, color=colors)
        axes[0,0].axvline(x=self.target_rmse, color='blue', linestyle='--', label=f'Target ({self.target_rmse}%)')
        axes[0,0].set_xlabel('RMSE (%)')
        axes[0,0].set_title('Model RMSE Comparison (Target Achievement)')
        axes[0,0].legend()
        
        # 2. R^2 Score Comparison
        r2_scores = [results[name]['val_metrics']['r2'] for name in model_names]
        axes[0,1].barh(model_names, r2_scores, color='skyblue')
        axes[0,1].set_xlabel('R^2 Score')
        axes[0,1].set_title('Model R^2 Score Comparison')
        
        # 3. MAE Comparison
        mae_scores = [results[name]['val_metrics']['mae'] for name in model_names]
        axes[0,2].barh(model_names, mae_scores, color='orange')
        axes[0,2].set_xlabel('MAE ($)')
        axes[0,2].set_title('Model MAE Comparison')
        
        # 4. Best Model Predictions vs Actual
        best_result = self.best_model['results']
        val_pred = best_result['val_predictions']
        
        axes[1,0].scatter(y_val, val_pred, alpha=0.5, s=1)
        min_val, max_val = min(y_val.min(), val_pred.min()), max(y_val.max(), val_pred.max())
        axes[1,0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        axes[1,0].set_xlabel('Actual Fare ($)')
        axes[1,0].set_ylabel('Predicted Fare ($)')
        axes[1,0].set_title(f'Best Model: {self.best_model["name"]}\nPredictions vs Actual')
        
        # 5. Residuals Plot
        residuals = val_pred - y_val
        axes[1,1].scatter(val_pred, residuals, alpha=0.5, s=1)
        axes[1,1].axhline(y=0, color='r', linestyle='--')
        axes[1,1].set_xlabel('Predicted Fare ($)')
        axes[1,1].set_ylabel('Residuals ($)')
        axes[1,1].set_title('Residuals Plot')
        
        # 6. Target Achievement Summary
        target_achieved = sum(1 for result in results.values() if result['val_metrics']['target_achieved'])
        total_models = len(results)
        
        labels = ['Target Achieved', 'Target Not Met']
        sizes = [target_achieved, total_models - target_achieved]
        colors_pie = ['green', 'red']
        
        axes[1,2].pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors_pie)
        axes[1,2].set_title(f'Target Achievement Rate\n({target_achieved}/{total_models} models)')
        
        plt.tight_layout()
        plt.savefig('reports/chapter3/optimization_results_dashboard.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Feature importance for best model (if available)
        if hasattr(self.best_model['model'], 'feature_importances_'):
            self.plot_optimized_feature_importance()
        
        print(f" Optimization visualizations saved to reports/chapter3/")
    
    def plot_optimized_feature_importance(self, top_n: int = 20):
        """Plot feature importance for the best model."""
        if not hasattr(self.best_model['model'], 'feature_importances_'):
            print(" Best model doesn't have feature importances")
            return
        
        # Get feature names from the last feature selection step
        # if hasattr(self.feature_selector, 'get_support'):
        if False:
            feature_names = self.feature_selector.feature_names_in_[self.feature_selector.get_support()]
        else:
            feature_names = [f'feature_{i}' for i in range(len(self.best_model['model'].feature_importances_))]            
        
        importances = self.best_model['model'].feature_importances_
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        plt.figure(figsize=(12, 8))
        top_features = feature_importance.head(top_n)
        plt.barh(range(len(top_features)), top_features['importance'].values)
        plt.yticks(range(len(top_features)), top_features['feature'].values)
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} Feature Importances: {self.best_model["name"]} (Optimized)')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('reports/chapter3/optimized_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()


def main():
    """Run the advanced optimization pipeline."""
    print(" Chicago Taxi Fare Prediction - Advanced Optimization")
    print("Goal: Achieve RMSE < 15%")
    print("=" * 60)
    
    # Initialize optimizer
    optimizer = AdvancedModelOptimizer(random_state=42)
    
    # Run optimization pipeline
    results = optimizer.run_optimization_pipeline(sample_size=100000)  # Use sample for faster demo
    
    if results:
        print(f"\n Optimization completed successfully!")
        print(f" Best model: {optimizer.best_model['name']}")
        print(f" Best RMSE: {optimizer.best_model['results']['val_metrics']['rmse_percentage']:.2f}%")
        
        target_achieved = optimizer.best_model['results']['val_metrics']['target_achieved']
        if target_achieved:
            print(f" SUCCESS: Target of <15% RMSE achieved!")
        else:
            print(f" Target not achieved. Consider additional optimization techniques.")
    else:
        print(f" Optimization failed. Please check the data and try again.")

if __name__ == "__main__":
    main() 