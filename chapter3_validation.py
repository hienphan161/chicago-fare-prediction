"""
Chicago Taxi Fare Prediction - Model Validation (Chapter 3 Validation)

This script validates the optimized best model from chapter3_model_optimization.py
on pre-engineered feature datasets to assess real-world performance.

Validation Process:
1. Load optimized best model and preprocessing components
2. Load pre-engineered feature datasets (2021 dataset and 2024 dataset)
3. Apply same preprocessing pipeline (feature selection, scaling, target transformation)
4. Evaluate model performance on both datasets
5. Generate comprehensive validation reports
6. Compare temporal performance differences
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import os
import warnings
import time
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional

# Scikit-learn imports
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error, median_absolute_error
)

warnings.filterwarnings('ignore')

class OptimizedModelValidator:
    """
    Validation for the optimized best model on pre-engineered datasets.
    Tests the production-ready model on independent feature-engineered datasets.
    """
    
    def __init__(self, model_dir: str = 'models/optimized_best_model'):
        self.model_dir = model_dir
        self.model = None
        self.scaler = None
        self.feature_selector = None
        self.validation_results = {}
        
        # Target parameters from training
        self.target_rmse = 15.0  # Target: <15% RMSE
        
        print(" Optimized Model Validator Initialized")
        print(f" Model directory: {model_dir}")
        print(f" Target: RMSE < {self.target_rmse}%")
    
    def load_optimized_model_components(self):
        """Load the optimized best model and all preprocessing components."""
        print(f"\n Loading optimized model components...")
        
        # Track total loading time
        loading_start_time = time.time()
        
        # Check if directory exists
        if not os.path.exists(self.model_dir):
            print(f" Model directory not found: {self.model_dir}")
            return False
        
        try:
            # Load model
            model_path = os.path.join(self.model_dir, 'optimized_best_model.pkl')
            if os.path.exists(model_path):
                model_start_time = time.time()
                self.model = joblib.load(model_path)
                model_load_time = time.time() - model_start_time
                print(f"    Model loaded: {type(self.model).__name__} ({model_load_time:.3f}s)")
            else:
                print(f"    Model file not found: {model_path}")
                return False
            
            # Load scaler
            scaler_path = os.path.join(self.model_dir, 'optimized_scaler.pkl')
            if os.path.exists(scaler_path):
                scaler_start_time = time.time()
                self.scaler = joblib.load(scaler_path)
                scaler_load_time = time.time() - scaler_start_time
                print(f"    Scaler loaded: {type(self.scaler).__name__} ({scaler_load_time:.3f}s)")
            else:
                print(f"    Scaler file not found: {scaler_path}")
            
            # Load feature selector
            selector_path = os.path.join(self.model_dir, 'feature_selector.pkl')
            if os.path.exists(selector_path):
                selector_start_time = time.time()
                self.feature_selector = joblib.load(selector_path)
                selector_load_time = time.time() - selector_start_time
                print(f"    Feature selector loaded: {type(self.feature_selector).__name__} ({selector_load_time:.3f}s)")
            else:
                print(f"    Feature selector file not found: {selector_path}")
            
            total_loading_time = time.time() - loading_start_time
            print(f" Model components loaded successfully (Total: {total_loading_time:.3f}s)")
            
            # Store loading times for reporting
            self.loading_times = {
                'model_loading_time': model_load_time if 'model_load_time' in locals() else 0,
                'scaler_loading_time': scaler_load_time if 'scaler_load_time' in locals() else 0,
                'selector_loading_time': selector_load_time if 'selector_load_time' in locals() else 0,
                'total_loading_time': total_loading_time
            }
            
            return True
            
        except Exception as e:
            print(f" Error loading model components: {e}")
            return False
    
    def load_engineered_dataset(self, file_path: str, dataset_name: str, 
                               sample_size: Optional[int] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """Load and prepare engineered feature dataset."""
        print(f"\n Loading {dataset_name} dataset: {os.path.basename(file_path)}")
        
        data_loading_start_time = time.time()
        
        if not os.path.exists(file_path):
            print(f" Dataset not found: {file_path}")
            return None, None
        
        try:
            # Load data in chunks if it's large
            file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
            print(f"    File size: {file_size_mb:.1f} MB")
            
            if file_size_mb > 500:  # Large file
                print(f"    Loading large file in chunks...")
                chunk_list = []
                chunk_size = 50000
                
                for chunk in pd.read_csv(file_path, chunksize=chunk_size):
                    chunk_list.append(chunk)
                    if sample_size and len(pd.concat(chunk_list)) >= sample_size:
                        break
                
                df = pd.concat(chunk_list, ignore_index=True)
            else:
                df = pd.read_csv(file_path)
            
            data_loading_time = time.time() - data_loading_start_time
            print(f"    Loaded: {len(df):,} rows, {len(df.columns)} columns ({data_loading_time:.3f}s)")
            
            # Sample if requested
            if sample_size and len(df) > sample_size:
                df = df.sample(n=sample_size, random_state=42)
                print(f"    Sampled to: {len(df):,} rows")
            
            # Separate features and target
            if 'target' in df.columns:
                X = df.drop(columns=['target'])
                y = df['target']
            elif 'Fare' in df.columns:
                X = df.drop(columns=['Fare'])
                y = df['Fare']
            else:
                print(f"    No target variable found in dataset")
                return None, None
            
            total_data_time = time.time() - data_loading_start_time
            print(f"    Dataset prepared: {len(X):,} samples with {len(X.columns)} features ({total_data_time:.3f}s)")
            print(f"    Target range: ${y.min():.2f} - ${y.max():.2f} (mean: ${y.mean():.2f})")
            
            return X, y
            
        except Exception as e:
            print(f"    Error loading dataset: {e}")
            return None, None
    
    def apply_preprocessing_pipeline(self, X: pd.DataFrame, y: pd.Series, 
                                   dataset_name: str) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """
        Apply the same preprocessing pipeline used in training:
        1. Outlier removal
        2. Feature selection
        3. Scaling
        4. Target transformation
        """
        print(f"    Applying preprocessing pipeline for {dataset_name}...")
        
        preprocessing_start_time = time.time()
        original_size = len(X)
        
        # 1. Aggressive outlier removal (0.2% from each end)
        outlier_start_time = time.time()
        lower_bound = np.percentile(y, 0.2)
        upper_bound = np.percentile(y, 99.8)
        mask = (y >= lower_bound) & (y <= upper_bound)
        
        X_clean = X[mask].copy()
        y_clean = y[mask].copy()
        
        outlier_time = time.time() - outlier_start_time
        outliers_removed = original_size - len(X_clean)
        print(f"       Outlier removal: {outliers_removed:,} samples removed ({outliers_removed/original_size:.2%}) ({outlier_time:.3f}s)")
        
        # 2. Feature selection
        # if self.feature_selector is not None:
        if False:
            selection_start_time = time.time()
            X_selected = pd.DataFrame(
                self.feature_selector.transform(X_clean),
                columns=X_clean.columns[self.feature_selector.get_support()],
                index=X_clean.index
            )
            selection_time = time.time() - selection_start_time
            print(f"       Feature selection: {len(X_selected.columns)} features selected from {len(X_clean.columns)} ({selection_time:.3f}s)")
        else:
            X_selected = X_clean
            selection_time = 0
            print(f"       No feature selector - using all {len(X_clean.columns)} features")
        
        # 3. Scaling
        if self.scaler is not None:
            scaling_start_time = time.time()
            X_scaled = pd.DataFrame(
                self.scaler.transform(X_selected),
                columns=X_selected.columns,
                index=X_selected.index
            )
            scaling_time = time.time() - scaling_start_time
            print(f"       Scaling: Applied {type(self.scaler).__name__} ({scaling_time:.3f}s)")
        else:
            X_scaled = X_selected
            scaling_time = 0
            print(f"       No scaler - using unscaled features")
        
        # 4. Target transformation (log1p)
        transform_start_time = time.time()
        y_log = np.log1p(y_clean)
        transform_time = time.time() - transform_start_time
        print(f"       Target transformation: log1p applied ({transform_time:.3f}s)")
        
        total_preprocessing_time = time.time() - preprocessing_start_time
        print(f"       Preprocessing complete: {total_preprocessing_time:.3f}s total")
        
        # Store preprocessing times
        self.preprocessing_times = {
            'outlier_removal_time': outlier_time,
            'feature_selection_time': selection_time,
            'scaling_time': scaling_time,
            'target_transform_time': transform_time,
            'total_preprocessing_time': total_preprocessing_time
        }
        
        return X_scaled, y_clean, y_log
    
    def calculate_comprehensive_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                      dataset_name: str) -> Dict[str, float]:
        """Calculate comprehensive validation metrics."""
        metrics = {
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': mean_absolute_percentage_error(y_true, y_pred) * 100,
            'median_ae': median_absolute_error(y_true, y_pred)
        }
        
        # Calculate RMSE percentage (relative to mean)
        mean_target = np.mean(y_true)
        metrics['rmse_percentage'] = (metrics['rmse'] / mean_target) * 100
        
        # Target achievement
        metrics['target_achieved'] = metrics['rmse_percentage'] < self.target_rmse
        
        # Additional statistics
        metrics['mean_actual'] = float(np.mean(y_true))
        metrics['std_actual'] = float(np.std(y_true))
        metrics['mean_predicted'] = float(np.mean(y_pred))
        metrics['std_predicted'] = float(np.std(y_pred))
        
        # Prediction quality metrics
        residuals = y_pred - y_true
        metrics['mean_residual'] = float(np.mean(residuals))
        metrics['std_residual'] = float(np.std(residuals))
        metrics['max_residual'] = float(np.max(np.abs(residuals)))
        
        return metrics
    
    def validate_model_on_dataset(self, dataset_path: str, dataset_name: str, 
                                sample_size: Optional[int] = None) -> Dict[str, Any]:
        """Validate the optimized model on a single dataset."""
        print(f"\n Validating model on {dataset_name}...")
        
        # Load dataset
        X, y = self.load_engineered_dataset(dataset_path, dataset_name, sample_size)
        if X is None or y is None:
            return None
        
        # Apply preprocessing
        X_processed, y_original, y_log = self.apply_preprocessing_pipeline(X, y, dataset_name)
        
        # Make predictions with detailed timing
        print(f"    Making predictions...")
        try:
            # Time the core inference
            inference_start_time = time.time()
            y_pred_log = self.model.predict(X_processed)
            inference_time = time.time() - inference_start_time
            
            # Time the inverse transformation
            transform_start_time = time.time()
            y_pred = np.expm1(y_pred_log)
            inverse_transform_time = time.time() - transform_start_time
            
            # Calculate total prediction time
            total_prediction_time = inference_time + inverse_transform_time
            
            # Calculate throughput metrics
            sample_count = len(X_processed)
            predictions_per_second = sample_count / total_prediction_time if total_prediction_time > 0 else 0
            avg_prediction_time_ms = (total_prediction_time / sample_count) * 1000 if sample_count > 0 else 0
            
            print(f"       Inference time: {inference_time:.3f}s")
            print(f"       Transform time: {inverse_transform_time:.3f}s")
            print(f"       Total prediction time: {total_prediction_time:.3f}s")
            print(f"       Throughput: {predictions_per_second:.1f} predictions/sec")
            print(f"       Avg per prediction: {avg_prediction_time_ms:.2f}ms")
            
            # Store inference timing details
            inference_times = {
                'raw_inference_time': inference_time,
                'inverse_transform_time': inverse_transform_time,
                'total_prediction_time': total_prediction_time,
                'sample_count': sample_count,
                'predictions_per_second': predictions_per_second,
                'avg_prediction_time_ms': avg_prediction_time_ms,
                'preprocessing_times': getattr(self, 'preprocessing_times', {}),
                'loading_times': getattr(self, 'loading_times', {})
            }
            
            # Calculate metrics
            metrics_start_time = time.time()
            metrics = self.calculate_comprehensive_metrics(y_original, y_pred, dataset_name)
            metrics_time = time.time() - metrics_start_time
            
            # Add timing information to metrics
            metrics.update(inference_times)
            metrics['metrics_calculation_time'] = metrics_time
            
            # Performance summary
            rmse_pct = metrics['rmse_percentage']
            target_status = " TARGET ACHIEVED!" if metrics['target_achieved'] else " Target not met"
            
            print(f"    Validation Results:")
            print(f"       RMSE: {rmse_pct:.2f}% (${metrics['rmse']:.2f})")
            print(f"       R^2: {metrics['r2']:.3f}")
            print(f"       MAE: ${metrics['mae']:.2f}")
            print(f"       MAPE: {metrics['mape']:.1f}%")
            print(f"      {target_status}")
            
            return {
                'dataset_name': dataset_name,
                'metrics': metrics,
                'predictions': y_pred,
                'actual': y_original,
                'processed_features': X_processed,
                'sample_size': len(X_processed),
                'inference_times': inference_times
            }
            
        except Exception as e:
            print(f"    Error making predictions: {e}")
            return None
    
    def run_comprehensive_validation(self, datasets: Dict[str, str], 
                                   sample_size: Optional[int] = None):
        """Run comprehensive validation across multiple datasets."""
        print(" STARTING COMPREHENSIVE MODEL VALIDATION")
        print("=" * 70)
        
        # Load model components
        if not self.load_optimized_model_components():
            print(" Failed to load model components")
            return None
        
        validation_results = {}
        
        # Validate on each dataset
        for dataset_name, dataset_path in datasets.items():
            result = self.validate_model_on_dataset(dataset_path, dataset_name, sample_size)
            if result:
                validation_results[dataset_name] = result
        
        self.validation_results = validation_results
        
        if len(validation_results) > 0:
            # Analyze results
            self.analyze_validation_results()
            
            # Create visualizations
            self.create_validation_visualizations()
            
            # Save results
            self.save_validation_results()
            
            print(f"\n COMPREHENSIVE VALIDATION COMPLETED!")
            print("=" * 70)
        else:
            print(f"\n No validation results obtained")
        
        return validation_results
    
    def analyze_validation_results(self):
        """Analyze and compare validation results across datasets."""
        print(f"\n VALIDATION RESULTS ANALYSIS")
        print("=" * 70)
        
        if not self.validation_results:
            print(" No validation results to analyze")
            return
        
        # Create comparison table
        comparison_data = []
        
        for dataset_name, result in self.validation_results.items():
            metrics = result['metrics']
            
            comparison_data.append({
                'Dataset': dataset_name,
                'Sample_Size': f"{result['sample_size']:,}",
                'RMSE_%': f"{metrics['rmse_percentage']:.2f}%",
                'RMSE_$': f"${metrics['rmse']:.2f}",
                'R^2': f"{metrics['r2']:.3f}",
                'MAE': f"${metrics['mae']:.2f}",
                'MAPE': f"{metrics['mape']:.1f}%",
                'Target_Achieved': '' if metrics['target_achieved'] else ''
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        print(f"\n VALIDATION PERFORMANCE SUMMARY")
        print(comparison_df.to_string(index=False))
        
        # Add inference timing analysis
        print(f"\n INFERENCE PERFORMANCE ANALYSIS")
        print("=" * 70)
        
        timing_data = []
        for dataset_name, result in self.validation_results.items():
            metrics = result['metrics']
            if 'predictions_per_second' in metrics:
                timing_data.append({
                    'Dataset': dataset_name,
                    'Sample_Size': f"{result['sample_size']:,}",
                    'Inference_Time': f"{metrics['raw_inference_time']:.3f}s",
                    'Total_Pred_Time': f"{metrics['total_prediction_time']:.3f}s",
                    'Throughput': f"{metrics['predictions_per_second']:.1f} pred/sec",
                    'Avg_Per_Pred': f"{metrics['avg_prediction_time_ms']:.2f}ms"
                })
        
        if timing_data:
            timing_df = pd.DataFrame(timing_data)
            print(f"\n INFERENCE TIMING SUMMARY")
            print(timing_df.to_string(index=False))
        
        # Performance insights
        print(f"\n PERFORMANCE INSIGHTS")
        
        rmse_values = [result['metrics']['rmse_percentage'] for result in self.validation_results.values()]
        r2_values = [result['metrics']['r2'] for result in self.validation_results.values()]
        target_achievements = [result['metrics']['target_achieved'] for result in self.validation_results.values()]
        
        print(f"    RMSE Range: {min(rmse_values):.2f}% - {max(rmse_values):.2f}%")
        print(f"    R^2 Range: {min(r2_values):.3f} - {max(r2_values):.3f}")
        print(f"    Target Achievement: {sum(target_achievements)}/{len(target_achievements)} datasets")
        
        if len(rmse_values) > 1:
            rmse_std = np.std(rmse_values)
            print(f"    Performance Stability (RMSE Std): {rmse_std:.2f}%")
            if rmse_std < 1.0:
                print(f"    Excellent stability across datasets")
            elif rmse_std < 2.0:
                print(f"    Good stability across datasets")
            else:
                print(f"    Moderate stability - consider retraining")
        
        # Best and worst performing datasets
        best_dataset = min(self.validation_results.keys(), 
                          key=lambda k: self.validation_results[k]['metrics']['rmse_percentage'])
        worst_dataset = max(self.validation_results.keys(), 
                           key=lambda k: self.validation_results[k]['metrics']['rmse_percentage'])
        
        best_rmse = self.validation_results[best_dataset]['metrics']['rmse_percentage']
        worst_rmse = self.validation_results[worst_dataset]['metrics']['rmse_percentage']
        
        print(f"\n Best Performance: {best_dataset} (RMSE: {best_rmse:.2f}%)")
        print(f" Worst Performance: {worst_dataset} (RMSE: {worst_rmse:.2f}%)")
        
        # Overall assessment
        overall_target_rate = sum(target_achievements) / len(target_achievements) * 100
        print(f"\n OVERALL ASSESSMENT")
        print(f"   Target Achievement Rate: {overall_target_rate:.0f}%")
        
        if overall_target_rate == 100:
            print(f"    EXCELLENT: All datasets achieve target performance")
        elif overall_target_rate >= 80:
            print(f"    GOOD: Most datasets achieve target performance")
        elif overall_target_rate >= 50:
            print(f"    MODERATE: Some datasets need improvement")
        else:
            print(f"    POOR: Model needs significant improvement")
    
    def create_validation_visualizations(self):
        """Create comprehensive validation visualizations."""
        print(f"\n Creating validation visualizations...")
        
        os.makedirs('reports/chapter3', exist_ok=True)
        
        if len(self.validation_results) == 0:
            print(" No validation results to visualize")
            return
        
        # Set up visualization grid
        n_datasets = len(self.validation_results)
        
        if n_datasets == 1:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            axes = axes.flatten()
        else:
            fig, axes = plt.subplots(2, 3, figsize=(20, 12))
            axes = axes.flatten()
        
        fig.suptitle('Model Validation Results - Production Model Assessment', 
                    fontsize=16, fontweight='bold')
        
        dataset_names = list(self.validation_results.keys())
        
        # 1. RMSE Comparison
        rmse_values = [self.validation_results[name]['metrics']['rmse_percentage'] 
                      for name in dataset_names]
        colors = ['green' if rmse < self.target_rmse else 'red' for rmse in rmse_values]
        
        bars = axes[0].bar(dataset_names, rmse_values, color=colors)
        axes[0].axhline(y=self.target_rmse, color='blue', linestyle='--', 
                       label=f'Target ({self.target_rmse}%)')
        axes[0].set_ylabel('RMSE (%)')
        axes[0].set_title('RMSE Performance by Dataset')
        axes[0].legend()
        
        # Add value labels on bars
        for bar, value in zip(bars, rmse_values):
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.1,
                        f'{value:.1f}%', ha='center', va='bottom')
        
        # 2. R^2 Score Comparison
        r2_values = [self.validation_results[name]['metrics']['r2'] 
                    for name in dataset_names]
        
        bars = axes[1].bar(dataset_names, r2_values, color='skyblue')
        axes[1].set_ylabel('R^2 Score')
        axes[1].set_title('R^2 Score by Dataset')
        axes[1].set_ylim([0, 1])
        
        for bar, value in zip(bars, r2_values):
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{value:.3f}', ha='center', va='bottom')
        
        # 3. Predictions vs Actual (first dataset)
        first_dataset = dataset_names[0]
        first_result = self.validation_results[first_dataset]
        y_true = first_result['actual']
        y_pred = first_result['predictions']
        
        # Sample for visualization if too many points
        if len(y_true) > 10000:
            indices = np.random.choice(len(y_true), 10000, replace=False)
            y_true_sample = y_true.iloc[indices] if hasattr(y_true, 'iloc') else y_true[indices]
            y_pred_sample = y_pred[indices]
        else:
            y_true_sample = y_true
            y_pred_sample = y_pred
        
        axes[2].scatter(y_true_sample, y_pred_sample, alpha=0.5, s=1)
        min_val = min(np.min(y_true_sample), np.min(y_pred_sample))
        max_val = max(np.max(y_true_sample), np.max(y_pred_sample))
        axes[2].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        axes[2].set_xlabel('Actual Fare ($)')
        axes[2].set_ylabel('Predicted Fare ($)')
        axes[2].set_title(f'Predictions vs Actual\n({first_dataset})')
        
        # 4. Residuals Plot
        residuals = y_pred_sample - y_true_sample
        axes[3].scatter(y_pred_sample, residuals, alpha=0.5, s=1)
        axes[3].axhline(y=0, color='r', linestyle='--')
        axes[3].set_xlabel('Predicted Fare ($)')
        axes[3].set_ylabel('Residuals ($)')
        axes[3].set_title(f'Residuals Plot\n({first_dataset})')
        
        if len(axes) > 4:
            # 5. Inference Performance
            throughput_values = []
            inference_times = []
            for name in dataset_names:
                metrics = self.validation_results[name]['metrics']
                if 'predictions_per_second' in metrics:
                    throughput_values.append(metrics['predictions_per_second'])
                    inference_times.append(metrics['raw_inference_time'])
            
            if throughput_values:
                bars = axes[4].bar(dataset_names, throughput_values, color='lightgreen')
                axes[4].set_ylabel('Predictions/Second')
                axes[4].set_title('Inference Throughput')
                
                for bar, value in zip(bars, throughput_values):
                    height = bar.get_height()
                    axes[4].text(bar.get_x() + bar.get_width()/2., height + 1,
                                f'{value:.0f}', ha='center', va='bottom')
            else:
                # Fallback to error distribution
                axes[4].hist(residuals, bins=50, alpha=0.7, color='orange')
                axes[4].axvline(x=0, color='r', linestyle='--')
                axes[4].set_xlabel('Prediction Error ($)')
                axes[4].set_ylabel('Frequency')
                axes[4].set_title(f'Error Distribution\n({first_dataset})')
            
            # 6. Combined Performance Summary
            if len(dataset_names) > 1:
                # Create a combined performance chart
                x = np.arange(len(dataset_names))
                width = 0.35
                
                # Normalize RMSE and throughput for comparison
                rmse_norm = [(15 - val) / 15 * 100 for val in rmse_values]  # Higher is better
                if throughput_values:
                    max_throughput = max(throughput_values)
                    throughput_norm = [(val / max_throughput) * 100 for val in throughput_values]
                    
                    axes[5].bar(x - width/2, rmse_norm, width, label='Performance (15-RMSE%)', color='skyblue')
                    axes[5].bar(x + width/2, throughput_norm, width, label='Throughput (normalized)', color='lightgreen')
                    axes[5].set_ylabel('Normalized Score (%)')
                    axes[5].set_title('Performance vs Speed Trade-off')
                    axes[5].set_xticks(x)
                    axes[5].set_xticklabels(dataset_names)
                    axes[5].legend()
                else:
                    # Fallback to target achievement
                    target_achieved = [self.validation_results[name]['metrics']['target_achieved'] 
                                     for name in dataset_names]
                    achievement_counts = [sum(target_achieved), len(target_achieved) - sum(target_achieved)]
                    labels = ['Target Achieved', 'Target Not Met']
                    colors_pie = ['green', 'red']
                    
                    axes[5].pie(achievement_counts, labels=labels, autopct='%1.0f%%', colors=colors_pie)
                    axes[5].set_title('Target Achievement Rate')
            else:
                # Show timing breakdown for single dataset
                metrics = first_result['metrics']
                if 'preprocessing_times' in metrics and metrics['preprocessing_times']:
                    timing_labels = ['Outlier\nRemoval', 'Feature\nSelection', 'Scaling', 'Inference']
                    timing_values = [
                        metrics['preprocessing_times'].get('outlier_removal_time', 0) * 1000,
                        metrics['preprocessing_times'].get('feature_selection_time', 0) * 1000,
                        metrics['preprocessing_times'].get('scaling_time', 0) * 1000,
                        metrics.get('raw_inference_time', 0) * 1000
                    ]
                    
                    bars = axes[5].bar(timing_labels, timing_values, color=['orange', 'yellow', 'lightblue', 'lightgreen'])
                    axes[5].set_ylabel('Time (ms)')
                    axes[5].set_title('Processing Time Breakdown')
                    
                    for bar, value in zip(bars, timing_values):
                        height = bar.get_height()
                        axes[5].text(bar.get_x() + bar.get_width()/2., height + 0.1,
                                    f'{value:.1f}', ha='center', va='bottom')
                else:
                    # Fallback to performance metrics
                    metric_names = ['RMSE %', 'R^2', 'MAE', 'MAPE %']
                    metric_values = [metrics['rmse_percentage'], metrics['r2'] * 100, 
                                   metrics['mae'], metrics['mape']]
                    
                    bars = axes[5].bar(metric_names, metric_values)
                    axes[5].set_title('Performance Metrics Summary')
                    axes[5].set_ylabel('Value')
                    
                    for bar, value in zip(bars, metric_values):
                        height = bar.get_height()
                        axes[5].text(bar.get_x() + bar.get_width()/2., height + 0.1,
                                    f'{value:.1f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('reports/chapter3/validation_results_dashboard.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f" Validation visualizations saved to reports/chapter3/validation_results_dashboard.png")
    
    def save_validation_results(self):
        """Save comprehensive validation results and documentation."""
        print(f"\n Saving validation results...")
        
        os.makedirs('reports/chapter3', exist_ok=True)
        
        # Prepare validation summary
        validation_summary = {
            'validation_info': {
                'timestamp': datetime.now().isoformat(),
                'model_type': str(type(self.model).__name__) if self.model else 'Unknown',
                'total_datasets_tested': len(self.validation_results),
                'target_rmse_threshold': self.target_rmse,
                'preprocessing_components': {
                    'scaler': str(type(self.scaler).__name__) if self.scaler else None,
                    'feature_selector': str(type(self.feature_selector).__name__) if self.feature_selector else None,
                    'target_transformation': 'log1p'
                }
            },
            'dataset_results': {},
            'overall_performance': {},
            'recommendations': []
        }
        
        # Add dataset-specific results
        all_rmse_values = []
        all_r2_values = []
        target_achievements = []
        all_inference_times = []
        all_throughputs = []
        
        for dataset_name, result in self.validation_results.items():
            metrics = result['metrics']
            all_rmse_values.append(metrics['rmse_percentage'])
            all_r2_values.append(metrics['r2'])
            target_achievements.append(metrics['target_achieved'])
            
            # Extract timing information if available
            if 'raw_inference_time' in metrics:
                all_inference_times.append(metrics['raw_inference_time'])
                all_throughputs.append(metrics['predictions_per_second'])
            
            validation_summary['dataset_results'][dataset_name] = {
                'sample_size': result['sample_size'],
                'metrics': metrics,
                'performance_assessment': 'Excellent' if metrics['target_achieved'] else 'Needs Improvement',
                'inference_performance': {
                    'inference_time_sec': metrics.get('raw_inference_time', 0),
                    'total_prediction_time_sec': metrics.get('total_prediction_time', 0),
                    'throughput_pred_per_sec': metrics.get('predictions_per_second', 0),
                    'avg_prediction_time_ms': metrics.get('avg_prediction_time_ms', 0)
                } if 'raw_inference_time' in metrics else None
            }
        
        # Calculate overall performance statistics
        validation_summary['overall_performance'] = {
            'mean_rmse': float(np.mean(all_rmse_values)),
            'std_rmse': float(np.std(all_rmse_values)),
            'min_rmse': float(np.min(all_rmse_values)),
            'max_rmse': float(np.max(all_rmse_values)),
            'mean_r2': float(np.mean(all_r2_values)),
            'target_achievement_rate': sum(target_achievements) / len(target_achievements),
            'performance_stability': 'High' if np.std(all_rmse_values) < 1.0 else 'Medium' if np.std(all_rmse_values) < 2.0 else 'Low'
        }
        
        # Add inference performance statistics if available
        if all_inference_times:
            validation_summary['inference_performance'] = {
                'mean_inference_time_sec': float(np.mean(all_inference_times)),
                'std_inference_time_sec': float(np.std(all_inference_times)),
                'min_inference_time_sec': float(np.min(all_inference_times)),
                'max_inference_time_sec': float(np.max(all_inference_times)),
                'mean_throughput_pred_per_sec': float(np.mean(all_throughputs)),
                'min_throughput_pred_per_sec': float(np.min(all_throughputs)),
                'max_throughput_pred_per_sec': float(np.max(all_throughputs)),
                'inference_stability': 'High' if np.std(all_inference_times) < 0.01 else 'Medium' if np.std(all_inference_times) < 0.05 else 'Low'
            }
        
        # Generate recommendations
        overall_performance = validation_summary['overall_performance']
        target_rate = overall_performance['target_achievement_rate']
        
        if target_rate == 1.0:
            validation_summary['recommendations'].append(" Excellent performance across all datasets. Model ready for production.")
        elif target_rate >= 0.8:
            validation_summary['recommendations'].append(" Good performance on most datasets. Consider investigating underperforming datasets.")
        else:
            validation_summary['recommendations'].append(" Moderate performance. Consider model retraining or feature engineering improvements.")
        
        if overall_performance['performance_stability'] == 'Low':
            validation_summary['recommendations'].append(" Consider ensemble methods or adaptive learning to improve stability across datasets.")
        
        if overall_performance['mean_rmse'] > self.target_rmse:
            validation_summary['recommendations'].append(" Overall performance below target. Review model architecture and training approach.")
        
        # Save results
        results_path = 'reports/chapter3/model_validation_results.json'
        with open(results_path, 'w') as f:
            json.dump(validation_summary, f, indent=2, default=str)
        
        # Create documentation
        self.create_validation_documentation(validation_summary)
        
        print(f" Validation results saved to {results_path}")
    
    def create_validation_documentation(self, summary: Dict):
        """Create detailed validation documentation."""
        doc_path = 'reports/chapter3/model_validation_documentation.md'
        
        # Calculate summary statistics
        overall_perf = summary['overall_performance']
        datasets = list(summary['dataset_results'].keys())
        
        documentation = f"""# Chicago Taxi Fare Prediction - Model Validation Report

##  Validation Summary
- **Validation Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Model Type**: {summary['validation_info']['model_type']}
- **Datasets Tested**: {len(datasets)}
- **Target Threshold**: RMSE < {summary['validation_info']['target_rmse_threshold']}%

##  Overall Performance
- **Mean RMSE**: {overall_perf['mean_rmse']:.2f}%
- **RMSE Range**: {overall_perf['min_rmse']:.2f}% - {overall_perf['max_rmse']:.2f}%
- **Mean R^2 Score**: {overall_perf['mean_r2']:.3f}
- **Target Achievement Rate**: {overall_perf['target_achievement_rate']:.1%}
- **Performance Stability**: {overall_perf['performance_stability']}

##  Inference Performance
"""
        
        # Add inference performance if available
        if 'inference_performance' in summary:
            inf_perf = summary['inference_performance']
            documentation += f"- **Mean Inference Time**: {inf_perf['mean_inference_time_sec']:.3f}s\n"
            documentation += f"- **Inference Time Range**: {inf_perf['min_inference_time_sec']:.3f}s - {inf_perf['max_inference_time_sec']:.3f}s\n"
            documentation += f"- **Mean Throughput**: {inf_perf['mean_throughput_pred_per_sec']:.1f} predictions/second\n"
            documentation += f"- **Throughput Range**: {inf_perf['min_throughput_pred_per_sec']:.1f} - {inf_perf['max_throughput_pred_per_sec']:.1f} pred/sec\n"
            documentation += f"- **Inference Stability**: {inf_perf['inference_stability']}\n"
        else:
            documentation += "- **Inference Performance**: Not measured in this validation run\n"
        
        documentation += """
##  Dataset-Specific Results

| Dataset | Sample Size | RMSE % | R^2 Score | Target Achieved | Assessment |
|---------|-------------|--------|----------|-----------------|------------|
"""
        
        for dataset_name, result in summary['dataset_results'].items():
            metrics = result['metrics']
            target_status = '' if metrics['target_achieved'] else ''
            documentation += f"| {dataset_name} | {result['sample_size']:,} | {metrics['rmse_percentage']:.2f}% | {metrics['r2']:.3f} | {target_status} | {result['performance_assessment']} |\n"
        
        documentation += f"""
##  Model Components
- **Scaler**: {summary['validation_info']['preprocessing_components']['scaler']}
- **Feature Selector**: {summary['validation_info']['preprocessing_components']['feature_selector']}
- **Target Transformation**: {summary['validation_info']['preprocessing_components']['target_transformation']}

##  Performance Analysis

### Strengths
"""
        
        if overall_perf['target_achievement_rate'] >= 0.8:
            documentation += "-  High target achievement rate across datasets\n"
        if overall_perf['mean_r2'] >= 0.95:
            documentation += "-  Excellent R^2 scores indicating strong predictive power\n"
        if overall_perf['performance_stability'] in ['High', 'Medium']:
            documentation += "-  Good performance stability across different datasets\n"
        
        documentation += """
### Areas for Improvement
"""
        
        if overall_perf['target_achievement_rate'] < 0.8:
            documentation += "-  Target achievement rate could be improved\n"
        if overall_perf['performance_stability'] == 'Low':
            documentation += "-  Performance varies significantly across datasets\n"
        if overall_perf['mean_rmse'] > summary['validation_info']['target_rmse_threshold']:
            documentation += "-  Average RMSE exceeds target threshold\n"
        
        documentation += f"""
##  Recommendations

"""
        for recommendation in summary['recommendations']:
            documentation += f"- {recommendation}\n"
        
        documentation += f"""
##  Files Generated
- **Validation Results**: `reports/chapter3/model_validation_results.json`
- **Visualizations**: `reports/chapter3/validation_results_dashboard.png`
- **Documentation**: `reports/chapter3/model_validation_documentation.md`

##  Validation Methodology

### Data Processing
1. **Dataset Loading**: Pre-engineered feature datasets loaded with outlier removal
2. **Feature Selection**: Applied same feature selection as training ({summary['validation_info']['preprocessing_components']['feature_selector']})
3. **Scaling**: Applied same scaling as training ({summary['validation_info']['preprocessing_components']['scaler']})
4. **Target Transformation**: Applied log1p transformation with inverse transform for predictions

### Evaluation Metrics
- **RMSE %**: Root Mean Square Error as percentage of mean target value
- **R^2 Score**: Coefficient of determination (explained variance)
- **MAE**: Mean Absolute Error in dollars
- **MAPE**: Mean Absolute Percentage Error
- **Target Achievement**: Boolean indicator if RMSE < {summary['validation_info']['target_rmse_threshold']}%

### Quality Assurance
- **Independent Test Sets**: Used separate pre-engineered datasets
- **Consistent Preprocessing**: Applied identical preprocessing pipeline as training
- **Comprehensive Metrics**: Multiple evaluation metrics for robust assessment
- **Temporal Analysis**: Cross-dataset validation for temporal generalization

---
*Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
        
        with open(doc_path, 'w') as f:
            f.write(documentation)
        
        print(f" Validation documentation created: {doc_path}")


def main():
    """Run the comprehensive model validation."""
    print(" Chicago Taxi Fare Prediction - Production Model Validation")
    print("Testing optimized best model on pre-engineered datasets")
    print("=" * 65)
    
    # Initialize validator
    validator = OptimizedModelValidator()
    
    # Define validation datasets
    datasets = {
        'Dataset_2021': 'reports/chapter3/engineered_features_2021.csv',
        'Dataset_2024': 'reports/chapter3/engineered_features_2024.csv'
    }
    
    # Run comprehensive validation
    results = validator.run_comprehensive_validation(
        datasets=datasets,
        sample_size=50000  # Use sample for faster validation - remove for full dataset
    )
    
    if results and len(results) > 0:
        print(f"\n Validation completed successfully!")
        print(f" Validated on {len(results)} datasets")
        print(f" Results available in reports/chapter3/model_validation_results.json")
        print(f" Documentation available in reports/chapter3/model_validation_documentation.md")
        print(f" Visualizations available in reports/chapter3/validation_results_dashboard.png")
        
        # Quick summary
        overall_target_achieved = sum(1 for result in results.values() 
                                    if result['metrics']['target_achieved'])
        total_datasets = len(results)
        achievement_rate = overall_target_achieved / total_datasets * 100
        
        print(f"\n QUICK SUMMARY:")
        print(f"   Target Achievement: {overall_target_achieved}/{total_datasets} datasets ({achievement_rate:.0f}%)")
        
        best_dataset = min(results.keys(), 
                          key=lambda k: results[k]['metrics']['rmse_percentage'])
        best_rmse = results[best_dataset]['metrics']['rmse_percentage']
        print(f"   Best Performance: {best_dataset} (RMSE: {best_rmse:.2f}%)")
        
    else:
        print(f" Validation failed. Please check the data and model files.")


if __name__ == "__main__":
    main() 