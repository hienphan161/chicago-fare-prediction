# Chicago Taxi Fare Prediction

An end-to-end machine learning pipeline for predicting taxi fares in Chicago using real-world data from the City of Chicago's open data portal.

## Project Overview

This project implements a complete ML pipeline that:
- Downloads and processes Chicago taxi trip data (2021 & 2024)
- Performs comprehensive exploratory data analysis
- Engineers predictive features from raw trip data
- Trains and compares multiple regression models
- Optimizes the best model to achieve < 15% RMSE
- Validates model performance across different time periods

**Best Model Performance**: GradientBoosting achieved **R^2 = 0.9985** with **RMSE = $0.58**

## Project Structure

```
chicago-fare-prediction/
|-- chapter1_download_file.py      # Data acquisition
|-- chapter1_exploration.py        # Exploratory data analysis
|-- chapter1_visualization.py      # Outlier detection & demand analysis
|-- chapter2_strategic_analysis.py # Business insights & market intelligence
|-- chapter3_feature_engineering.py # Feature creation pipeline
|-- chapter3_model_training.py     # Multi-model training & comparison
|-- chapter3_model_optimization.py # Advanced optimization techniques
|-- chapter3_validation.py         # Model validation on holdout data
|-- requirements.txt
|-- models/                        # Trained model artifacts
|   |-- best_model/
|   |-- optimized_best_model/
|   |-- checkpoints/
|   |-- optimized_checkpoints/
|-- reports/                       # Analysis outputs & visualizations
    |-- chapter1/
    |-- chapter2/
    |-- chapter3/
```

## Results

### Model Training Comparison (12 Models)

| Model | R^2 | RMSE ($) | MAE ($) | MAPE (%) |
|-------|-----|----------|---------|----------|
| **Gradient Boosting** | **0.9989** | **2.18** | **0.97** | **6.61** |
| Decision Tree | 0.9957 | 4.31 | 0.26 | 1.01 |
| Extra Trees | 0.9788 | 9.62 | 0.57 | 2.83 |
| Neural Network | 0.9793 | 9.50 | 2.62 | 21.82 |
| Elastic Net | 0.9826 | 8.72 | 3.22 | 27.77 |
| Lasso Regression | 0.9766 | 10.10 | 3.33 | 27.91 |
| Ridge Regression | 0.9737 | 10.72 | 3.95 | 36.58 |
| Linear Regression | 0.9732 | 10.82 | 3.99 | 36.71 |
| Random Forest | 0.9612 | 13.01 | 0.23 | 0.64 |
| AdaBoost | 0.9610 | 13.05 | 10.68 | 106.93 |
| K-Nearest Neighbors | 0.8914 | 21.77 | 2.53 | 13.51 |
| XGBoost | 0.8329 | 27.01 | 1.77 | 10.73 |

![Model Performance Comparison](reports/chapter3/model_performance_comparison.png)

### Optimized Model Performance

After applying advanced optimization techniques:

| Metric | Value |
|--------|-------|
| Best Model | GradientBoosting_Ultra |
| R^2 Score | 0.9985 |
| RMSE | $0.58 |
| MAE | $0.21 |
| MAPE | 1.14% |
| RMSE % | 0.58% |

![Optimized Feature Importance](reports/chapter3/optimized_feature_importance.png)

### Cross-Temporal Validation Results

Model validated on independent datasets from different time periods:

| Dataset | Sample Size | RMSE ($) | MAE ($) | R^2 | MAPE (%) | Throughput |
|---------|-------------|----------|---------|-----|----------|------------|
| 2021 Data | 49,899 | 0.37 | 0.17 | 0.9994 | 0.97% | 27,173 pred/sec |
| 2024 Data | 49,892 | 1.09 | 0.28 | 0.9955 | 1.39% | 28,404 pred/sec |

**Overall Performance:**
- Mean RMSE: 3.26%
- Mean R^2: 0.9974
- Target Achievement Rate: 100%
- Performance Assessment: **Excellent**

![Validation Results Dashboard](reports/chapter3/validation_results_dashboard.png)

### Optimization Techniques Applied

| Technique | Impact |
|-----------|--------|
| Log1p Target Transform | Reduced target std from 14.99 to 0.72 |
| Outlier Removal (0.2%) | Removed 175 extreme samples |
| Robust Scaling | Improved outlier resistance |
| Hyperparameter Tuning | 5-fold CV with GridSearch |

**Final Optimized Parameters:**
```json
{
  "learning_rate": 0.1,
  "max_depth": 7,
  "min_samples_leaf": 1,
  "min_samples_split": 2,
  "n_estimators": 100,
  "subsample": 1.0
}
```

![Optimization Results Dashboard](reports/chapter3/optimization_results_dashboard.png)

---

## Pipeline Details

### Chapter 1: Data Acquisition & Exploration

**`chapter1_download_file.py`**
- Downloads Chicago taxi datasets from City of Chicago API
- Supports 2021 (training) and 2024 (validation) datasets
- Memory-efficient streaming download with progress tracking

**`chapter1_exploration.py`**
- Comprehensive EDA with automatic column type detection
- Missing value analysis and visualization
- Numeric/categorical/datetime column profiling
- Correlation analysis and outlier detection
- Chicago taxi-specific analysis (fare, distance, tips, temporal patterns)

![Correlation Matrix](reports/chapter1/correlation_matrix.png)

**`chapter1_visualization.py`**
- Multiple outlier detection methods (IQR, Z-score, Isolation Forest, Modified Z-score)
- Temporal demand pattern analysis (hourly, daily, monthly)
- Demand heatmaps and trend visualizations

![Temporal Analysis](reports/chapter1/chicago_taxi_temporal_analysis.png)

![Fare & Distance Analysis](reports/chapter1/chicago_taxi_fare_distance_analysis.png)

### Chapter 2: Strategic Analysis

**`chapter2_strategic_analysis.py`**
- **Fare Economics**: Analysis of rides 10+ minutes, pricing by distance/time
- **Tip Intelligence**: Top tipping areas, payment method impact on tips
- **Dynamic Pricing**: Fare rates by duration, peak vs off-peak analysis
- **Executive Summary**: Market opportunity assessment, strategic recommendations
- **Interactive Dashboard**: Plotly-based visualization dashboard

![Fare Economics](reports/chapter2/mission_2_1_fare_economics.png)

![Tip Intelligence](reports/chapter2/mission_2_2_tip_intelligence.png)

![Dynamic Pricing](reports/chapter2/mission_2_3_dynamic_pricing.png)

### Chapter 3: Model Development

**`chapter3_feature_engineering.py`**
- **Temporal Features**: Hour, day, rush hours, cyclical encoding
- **Trip Features**: Duration, distance, speed, fare efficiency metrics
- **Location Features**: High-demand areas, airport/downtown flags, area statistics
- **Payment Features**: Payment type encoding, expected tip mapping
- **Interaction Features**: Time x distance, location x speed combinations
- Processes both 2021 (training) and 2024 (validation) datasets

**`chapter3_model_training.py`**

Trains and compares 12 different models:

| Model Type | Scaling Required |
|------------|------------------|
| Linear Regression | Yes |
| Ridge Regression | Yes |
| Lasso Regression | Yes |
| Elastic Net | Yes |
| Decision Tree | No |
| Random Forest | No |
| Extra Trees | No |
| Gradient Boosting | No |
| AdaBoost | No |
| XGBoost | No |
| K-Nearest Neighbors | Yes |
| Neural Network (MLP) | Yes |

Features:
- Automated hyperparameter tuning with GridSearchCV
- Model checkpointing during training
- Comprehensive metrics (RMSE, MAE, R^2, MAPE)
- Model registry for production deployment

![Feature Importance](reports/chapter3/feature_importance.png)

**`chapter3_model_optimization.py`**

Advanced optimization techniques to push RMSE below 15%:
- **Target Transformation**: Log1p transformation for skewed distributions
- **Aggressive Outlier Removal**: Percentile-based cleaning (0.2% extremes)
- **Feature Selection**: SelectKBest with f_regression
- **Robust Scaling**: RobustScaler for outlier resistance
- **Extensive Hyperparameter Tuning**: GridSearchCV with 5-fold CV
- **Ensemble Methods**: VotingRegressor and StackingRegressor

**`chapter3_validation.py`**
- Loads production model and preprocessing components
- Validates on independent 2021 and 2024 datasets
- Performance comparison across time periods
- Inference timing analysis (throughput, latency)
- Generates validation reports and visualizations

---

## Getting Started

### Prerequisites

- Python 3.8+
- pip package manager

### Installation

```bash
cd chicago-fare-prediction
pip install -r requirements.txt
```

### Usage

Run the pipeline in order:

```bash
# Step 1: Download data
python chapter1_download_file.py

# Step 2: Explore data
python chapter1_exploration.py
python chapter1_visualization.py

# Step 3: Strategic analysis
python chapter2_strategic_analysis.py

# Step 4: Feature engineering
python chapter3_feature_engineering.py

# Step 5: Train models
python chapter3_model_training.py

# Step 6: Optimize best model
python chapter3_model_optimization.py

# Step 7: Validate model
python chapter3_validation.py
```

## Data Source

Chicago Taxi Trip Data from the City of Chicago Open Data Portal:
- [2021 Dataset](https://data.cityofchicago.org/Transportation/Taxi-Trips-2021/9kgb-ykyt)
- [2024 Dataset](https://data.cityofchicago.org/Transportation/Taxi-Trips-2024/ajtu-isnz)

## Key Insights

1. **Temporal Patterns**: Peak demand during rush hours (7-9 AM, 4-6 PM)
2. **Distance Impact**: Fare per mile decreases with longer trips
3. **Payment Preference**: Credit card payments show 17x higher tip rates than cash
4. **Geographic Hotspots**: Airport (Area 76) and Downtown (Areas 8, 32) dominate demand
5. **Feature Importance**: Trip duration and distance are the strongest predictors

