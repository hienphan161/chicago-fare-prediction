# Chicago Taxi Fare Prediction - Model Validation Report

##  Validation Summary
- **Validation Date**: 2025-12-30 10:50:12
- **Model Type**: GradientBoostingRegressor
- **Datasets Tested**: 2
- **Target Threshold**: RMSE < 15.0%

##  Overall Performance
- **Mean RMSE**: 3.26%
- **RMSE Range**: 1.75% - 4.77%
- **Mean R^2 Score**: 0.997
- **Target Achievement Rate**: 100.0%
- **Performance Stability**: Medium

##  Inference Performance
- **Mean Inference Time**: 0.125s
- **Inference Time Range**: 0.125s - 0.125s
- **Mean Throughput**: 399200.8 predictions/second
- **Throughput Range**: 398296.3 - 400105.2 pred/sec
- **Inference Stability**: High

##  Dataset-Specific Results

| Dataset | Sample Size | RMSE % | R^2 Score | Target Achieved | Assessment |
|---------|-------------|--------|----------|-----------------|------------|
| Dataset_2021 | 49,899 | 1.75% | 0.999 |  | Excellent |
| Dataset_2024 | 49,892 | 4.77% | 0.995 |  | Excellent |

##  Model Components
- **Scaler**: RobustScaler
- **Feature Selector**: SelectKBest
- **Target Transformation**: log1p

##  Performance Analysis

### Strengths
-  High target achievement rate across datasets
-  Excellent R^2 scores indicating strong predictive power
-  Good performance stability across different datasets

### Areas for Improvement

##  Recommendations

-  Excellent performance across all datasets. Model ready for production.

##  Files Generated
- **Validation Results**: `reports/chapter3/model_validation_results.json`
- **Visualizations**: `reports/chapter3/validation_results_dashboard.png`
- **Documentation**: `reports/chapter3/model_validation_documentation.md`

##  Validation Methodology

### Data Processing
1. **Dataset Loading**: Pre-engineered feature datasets loaded with outlier removal
2. **Feature Selection**: Applied same feature selection as training (SelectKBest)
3. **Scaling**: Applied same scaling as training (RobustScaler)
4. **Target Transformation**: Applied log1p transformation with inverse transform for predictions

### Evaluation Metrics
- **RMSE %**: Root Mean Square Error as percentage of mean target value
- **R^2 Score**: Coefficient of determination (explained variance)
- **MAE**: Mean Absolute Error in dollars
- **MAPE**: Mean Absolute Percentage Error
- **Target Achievement**: Boolean indicator if RMSE < 15.0%

### Quality Assurance
- **Independent Test Sets**: Used separate pre-engineered datasets
- **Consistent Preprocessing**: Applied identical preprocessing pipeline as training
- **Comprehensive Metrics**: Multiple evaluation metrics for robust assessment
- **Temporal Analysis**: Cross-dataset validation for temporal generalization

---
*Generated on 2025-12-30 10:50:12*
