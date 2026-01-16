import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import os

# Configure plotting
plt.style.use('default')
sns.set_palette("husl")
warnings.filterwarnings('ignore')


class ComprehensiveEDA:
    """
    Comprehensive Exploratory Data Analysis for any pandas DataFrame.
    Provides detailed analysis of all column types with visualizations and insights.
    """

    def __init__(self, df: pd.DataFrame, target_column: Optional[str] = None):
        """
        Initialize EDA with a dataframe.

        Args:
            df: DataFrame to analyze
            target_column: Optional target column for supervised learning insights
        """
        self.df = df.copy()
        self.target_column = target_column
        self.numeric_columns = []
        self.categorical_columns = []
        self.datetime_columns = []
        self.boolean_columns = []

        self._categorize_columns()

    def _categorize_columns(self):
        """Categorize columns by data type."""
        for col in self.df.columns:
            dtype = str(self.df[col].dtype)

            # Check for datetime
            if 'datetime' in dtype or 'timestamp' in col.lower() or 'date' in col.lower():
                self.datetime_columns.append(col)
            # Check for boolean
            elif dtype == 'bool' or self.df[col].nunique() == 2:
                self.boolean_columns.append(col)
            # Check for numeric
            elif dtype in ['int64', 'int32', 'float64', 'float32'] or pd.api.types.is_numeric_dtype(self.df[col]):
                self.numeric_columns.append(col)
            # Everything else is categorical
            else:
                self.categorical_columns.append(col)

    def dataset_overview(self) -> Dict:
        """Generate comprehensive dataset overview."""
        print("=" * 80)
        print(" COMPREHENSIVE DATASET OVERVIEW")
        print("=" * 80)

        overview = {
            'shape': self.df.shape,
            'memory_usage_mb': self.df.memory_usage(deep=True).sum() / 1024 ** 2,
            'columns_by_type': {
                'numeric': len(self.numeric_columns),
                'categorical': len(self.categorical_columns),
                'datetime': len(self.datetime_columns),
                'boolean': len(self.boolean_columns)
            },
            'missing_values_total': self.df.isnull().sum().sum(),
            'duplicate_rows': self.df.duplicated().sum()
        }

        print(f" Dataset Shape: {overview['shape'][0]:,} rows x {overview['shape'][1]} columns")
        print(f" Memory Usage: {overview['memory_usage_mb']:.2f} MB")
        print(f" Numeric Columns: {overview['columns_by_type']['numeric']}")
        print(f"  Categorical Columns: {overview['columns_by_type']['categorical']}")
        print(f" Datetime Columns: {overview['columns_by_type']['datetime']}")
        print(f" Boolean Columns: {overview['columns_by_type']['boolean']}")
        print(f" Missing Values: {overview['missing_values_total']:,}")
        print(f" Duplicate Rows: {overview['duplicate_rows']:,}")

        return overview

    def missing_values_analysis(self):
        """Analyze missing values patterns."""
        print("\n" + "=" * 80)
        print(" MISSING VALUES ANALYSIS")
        print("=" * 80)

        missing_data = pd.DataFrame({
            'Column': self.df.columns,
            'Missing_Count': self.df.isnull().sum(),
            'Missing_Percentage': (self.df.isnull().sum() / len(self.df)) * 100,
            'Data_Type': self.df.dtypes
        })

        missing_data = missing_data[missing_data['Missing_Count'] > 0].sort_values('Missing_Percentage',
                                                                                   ascending=False)

        if len(missing_data) == 0:
            print(" No missing values found!")
            return

        print(f" Columns with missing values: {len(missing_data)}")
        print("\nDetailed breakdown:")
        for _, row in missing_data.iterrows():
            print(f"  {row['Column']:<30} {row['Missing_Count']:>8,} ({row['Missing_Percentage']:>6.2f}%)")

        # Visualize missing values if there are any
        if len(missing_data) > 0:
            plt.figure(figsize=(12, 6))

            plt.subplot(1, 2, 1)
            missing_data.plot(x='Column', y='Missing_Percentage', kind='bar', ax=plt.gca())
            plt.title('Missing Values by Column (%)')
            plt.xticks(rotation=45, ha='right')
            plt.ylabel('Missing Percentage')

            # Missing values heatmap
            plt.subplot(1, 2, 2)
            missing_cols = missing_data['Column'].tolist()[:10]  # Top 10 to avoid clutter
            if missing_cols:
                sns.heatmap(self.df[missing_cols].isnull(), cbar=True, yticklabels=False)
                plt.title('Missing Values Pattern')

            plt.tight_layout()
            plt.savefig('reports/chapter1/missing_values_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()

    def numeric_analysis(self):
        """Comprehensive analysis of numeric columns."""
        if not self.numeric_columns:
            print("\n No numeric columns found!")
            return

        print("\n" + "=" * 80)
        print(" NUMERIC COLUMNS ANALYSIS")
        print("=" * 80)

        print(f" Found {len(self.numeric_columns)} numeric columns:")
        print(f"   {', '.join(self.numeric_columns)}")

        # Statistical summary
        print("\n Statistical Summary:")
        numeric_df = self.df[self.numeric_columns]
        summary = numeric_df.describe()
        print(summary)

        # Detect outliers using IQR method
        print("\n Outlier Detection (IQR Method):")
        outlier_summary = {}
        for col in self.numeric_columns:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            outliers = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)]
            outlier_count = len(outliers)
            outlier_percentage = (outlier_count / len(self.df)) * 100

            outlier_summary[col] = {
                'count': outlier_count,
                'percentage': outlier_percentage,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            }

            print(f"  {col:<30} {outlier_count:>6,} ({outlier_percentage:>5.2f}%)")

        # Visualizations
        n_cols = min(len(self.numeric_columns), 4)
        n_rows = (len(self.numeric_columns) + n_cols - 1) // n_cols

        # Distributions
        plt.figure(figsize=(20, 5 * n_rows))
        for i, col in enumerate(self.numeric_columns):
            plt.subplot(n_rows, n_cols, i + 1)

            # Handle potential infinite or very large values
            data = self.df[col].dropna()
            if len(data) > 0:
                # Remove extreme outliers for better visualization
                q99 = data.quantile(0.99)
                q01 = data.quantile(0.01)
                data_filtered = data[(data >= q01) & (data <= q99)]

                plt.hist(data_filtered, bins=50, alpha=0.7, edgecolor='black')
                plt.title(f'{col} Distribution')
                plt.xlabel(col)
                plt.ylabel('Frequency')

        plt.tight_layout()
        plt.savefig('reports/chapter1/numeric_distributions.png', dpi=300, bbox_inches='tight')
        plt.show()

        # Box plots
        plt.figure(figsize=(20, 5 * n_rows))
        for i, col in enumerate(self.numeric_columns):
            plt.subplot(n_rows, n_cols, i + 1)

            data = self.df[col].dropna()
            if len(data) > 0:
                plt.boxplot(data, vert=True)
                plt.title(f'{col} Box Plot')
                plt.ylabel(col)

        plt.tight_layout()
        plt.savefig('reports/chapter1/numeric_boxplots.png', dpi=300, bbox_inches='tight')
        plt.show()

        # Correlation analysis
        if len(self.numeric_columns) > 1:
            print("\n Correlation Analysis:")
            correlation_matrix = numeric_df.corr()

            plt.figure(figsize=(12, 10))
            mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
            sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                        square=True, linewidths=0.5, cbar_kws={"shrink": .8})
            plt.title('Correlation Matrix')
            plt.tight_layout()
            plt.savefig('reports/chapter1/correlation_matrix.png', dpi=300, bbox_inches='tight')
            plt.show()

            # Find highly correlated pairs
            high_corr_pairs = []
            for i in range(len(correlation_matrix.columns)):
                for j in range(i + 1, len(correlation_matrix.columns)):
                    corr_value = correlation_matrix.iloc[i, j]
                    if abs(corr_value) > 0.7:  # High correlation threshold
                        high_corr_pairs.append((
                            correlation_matrix.columns[i],
                            correlation_matrix.columns[j],
                            corr_value
                        ))

            if high_corr_pairs:
                print(" Highly correlated pairs (|r| > 0.7):")
                for col1, col2, corr in high_corr_pairs:
                    print(f"  {col1}  {col2}: {corr:.3f}")
            else:
                print(" No highly correlated pairs found")

    def categorical_analysis(self):
        """Comprehensive analysis of categorical columns."""
        if not self.categorical_columns:
            print("\n No categorical columns found!")
            return

        print("\n" + "=" * 80)
        print(" CATEGORICAL COLUMNS ANALYSIS")
        print("=" * 80)

        print(f" Found {len(self.categorical_columns)} categorical columns:")

        categorical_summary = {}
        for col in self.categorical_columns:
            unique_count = self.df[col].nunique()
            most_frequent = self.df[col].mode().iloc[0] if len(self.df[col].mode()) > 0 else None
            most_frequent_count = self.df[col].value_counts().iloc[0] if len(self.df[col].value_counts()) > 0 else 0

            categorical_summary[col] = {
                'unique_values': unique_count,
                'most_frequent': most_frequent,
                'most_frequent_count': most_frequent_count,
                'most_frequent_percentage': (most_frequent_count / len(self.df)) * 100
            }

            print(f"\n {col}:")
            print(f"  Unique values: {unique_count:,}")
            print(
                f"  Most frequent: '{most_frequent}' ({most_frequent_count:,}, {categorical_summary[col]['most_frequent_percentage']:.2f}%)")

            # Show top values for high cardinality columns
            if unique_count > 10:
                print("  Top 10 values:")
                top_values = self.df[col].value_counts().head(10)
                for value, count in top_values.items():
                    percentage = (count / len(self.df)) * 100
                    print(f"    {str(value):<30} {count:>8,} ({percentage:>5.2f}%)")
            else:
                print("  All values:")
                all_values = self.df[col].value_counts()
                for value, count in all_values.items():
                    percentage = (count / len(self.df)) * 100
                    print(f"    {str(value):<30} {count:>8,} ({percentage:>5.2f}%)")

        # Visualize categorical distributions (for reasonable cardinality)
        low_cardinality_cols = [col for col in self.categorical_columns
                                if self.df[col].nunique() <= 20]

        if low_cardinality_cols:
            n_cols = min(len(low_cardinality_cols), 2)
            n_rows = (len(low_cardinality_cols) + n_cols - 1) // n_cols

            plt.figure(figsize=(15, 6 * n_rows))
            for i, col in enumerate(low_cardinality_cols):
                plt.subplot(n_rows, n_cols, i + 1)

                value_counts = self.df[col].value_counts()
                plt.bar(range(len(value_counts)), value_counts.values)
                plt.title(f'{col} Distribution')
                plt.xlabel(col)
                plt.ylabel('Count')
                plt.xticks(range(len(value_counts)), value_counts.index, rotation=45, ha='right')

            plt.tight_layout()
            plt.savefig('reports/chapter1/categorical_distributions.png', dpi=300, bbox_inches='tight')
            plt.show()

    def datetime_analysis(self):
        """Analyze datetime columns."""
        if not self.datetime_columns:
            print("\n No datetime columns found!")
            return

        print("\n" + "=" * 80)
        print(" DATETIME COLUMNS ANALYSIS")
        print("=" * 80)

        for col in self.datetime_columns:
            print(f"\n {col}:")

            # Convert to datetime if not already
            if not pd.api.types.is_datetime64_any_dtype(self.df[col]):
                try:
                    self.df[col] = pd.to_datetime(self.df[col])
                except:
                    print(f"   Could not convert {col} to datetime")
                    continue

            date_series = self.df[col].dropna()
            if len(date_series) == 0:
                print("   No valid dates found")
                continue

            print(f"  Date range: {date_series.min()} to {date_series.max()}")
            print(f"  Span: {(date_series.max() - date_series.min()).days} days")

            # Time-based analysis
            df_temp = pd.DataFrame({'date': date_series})
            df_temp['year'] = df_temp['date'].dt.year
            df_temp['month'] = df_temp['date'].dt.month
            df_temp['day_of_week'] = df_temp['date'].dt.day_name()
            df_temp['hour'] = df_temp['date'].dt.hour

            print("  Year distribution:")
            year_counts = df_temp['year'].value_counts().sort_index()
            for year, count in year_counts.items():
                print(f"    {year}: {count:,}")

            # Visualize temporal patterns
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))

            # Monthly distribution
            month_counts = df_temp['month'].value_counts().sort_index()
            axes[0, 0].bar(month_counts.index, month_counts.values)
            axes[0, 0].set_title(f'{col} - Monthly Distribution')
            axes[0, 0].set_xlabel('Month')
            axes[0, 0].set_ylabel('Count')

            # Day of week distribution
            day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            day_counts = df_temp['day_of_week'].value_counts().reindex(day_order)
            axes[0, 1].bar(range(len(day_counts)), day_counts.values)
            axes[0, 1].set_title(f'{col} - Day of Week Distribution')
            axes[0, 1].set_xlabel('Day of Week')
            axes[0, 1].set_ylabel('Count')
            axes[0, 1].set_xticks(range(len(day_counts)))
            axes[0, 1].set_xticklabels(day_counts.index, rotation=45)

            # Hourly distribution (if time info available)
            if df_temp['hour'].nunique() > 1:
                hour_counts = df_temp['hour'].value_counts().sort_index()
                axes[1, 0].bar(hour_counts.index, hour_counts.values)
                axes[1, 0].set_title(f'{col} - Hourly Distribution')
                axes[1, 0].set_xlabel('Hour')
                axes[1, 0].set_ylabel('Count')

            # Time series plot (sample if too many points)
            sample_size = min(10000, len(date_series))
            sample_dates = date_series.sample(sample_size).sort_values()
            axes[1, 1].plot(sample_dates, range(len(sample_dates)), alpha=0.7)
            axes[1, 1].set_title(f'{col} - Time Series')
            axes[1, 1].set_xlabel('Date')
            axes[1, 1].set_ylabel('Cumulative Count')

            plt.tight_layout()
            plt.savefig(f'reports/chapter1/datetime_analysis_{col}.png', dpi=300, bbox_inches='tight')
            plt.show()

    def data_quality_checks(self):
        """Perform comprehensive data quality checks."""
        print("\n" + "=" * 80)
        print(" DATA QUALITY CHECKS")
        print("=" * 80)

        issues = []

        # Check for negative values in columns that shouldn't have them
        potential_positive_cols = [col for col in self.numeric_columns
                                   if any(keyword in col.lower() for keyword in
                                          ['price', 'cost', 'fare', 'amount', 'distance', 'miles', 'time', 'seconds',
                                           'minutes'])]

        for col in potential_positive_cols:
            negative_count = (self.df[col] < 0).sum()
            if negative_count > 0:
                issues.append(f" {col}: {negative_count:,} negative values")
                print(f" {col}: {negative_count:,} negative values ({negative_count / len(self.df) * 100:.2f}%)")

        # Check for extremely large values (potential data entry errors)
        for col in self.numeric_columns:
            col_data = self.df[col].dropna()
            if len(col_data) > 0:
                q99 = col_data.quantile(0.99)
                q95 = col_data.quantile(0.95)
                if q99 > 100 * q95 and q99 > 0:  # 99th percentile is 100x larger than 95th
                    extreme_count = (col_data > q99).sum()
                    issues.append(f" {col}: {extreme_count} extremely large values (>{q99:.2f})")
                    print(f" {col}: {extreme_count} extremely large values (>{q99:.2f})")

        # Check for constant columns
        constant_cols = [col for col in self.df.columns if self.df[col].nunique() <= 1]
        if constant_cols:
            issues.append(f" Constant columns: {constant_cols}")
            print(f" Constant columns (no variation): {constant_cols}")

        # Check for high cardinality categorical columns
        high_cardinality_cols = [col for col in self.categorical_columns
                                 if self.df[col].nunique() > len(self.df) * 0.9]
        if high_cardinality_cols:
            issues.append(f" Very high cardinality categorical columns: {high_cardinality_cols}")
            print(f" Very high cardinality categorical columns: {high_cardinality_cols}")

        # Check for potential ID columns
        potential_id_cols = [col for col in self.df.columns
                             if 'id' in col.lower() and self.df[col].nunique() == len(self.df)]
        if potential_id_cols:
            print(f" Potential ID columns (unique values): {potential_id_cols}")

        if not issues:
            print(" No major data quality issues detected!")

        return issues

    def target_analysis(self):
        """Analyze target column if specified."""
        if not self.target_column or self.target_column not in self.df.columns:
            return

        print("\n" + "=" * 80)
        print(f" TARGET ANALYSIS: {self.target_column}")
        print("=" * 80)

        target_data = self.df[self.target_column]

        print(f" Target column: {self.target_column}")
        print(f"Data type: {target_data.dtype}")
        print(
            f"Missing values: {target_data.isnull().sum():,} ({target_data.isnull().sum() / len(target_data) * 100:.2f}%)")

        if pd.api.types.is_numeric_dtype(target_data):
            print(f" Target Statistics:")
            print(f"  Mean: {target_data.mean():.4f}")
            print(f"  Median: {target_data.median():.4f}")
            print(f"  Std: {target_data.std():.4f}")
            print(f"  Min: {target_data.min():.4f}")
            print(f"  Max: {target_data.max():.4f}")

            # Target distribution
            plt.figure(figsize=(12, 4))

            plt.subplot(1, 2, 1)
            plt.hist(target_data.dropna(), bins=50, alpha=0.7, edgecolor='black')
            plt.title(f'{self.target_column} Distribution')
            plt.xlabel(self.target_column)
            plt.ylabel('Frequency')

            plt.subplot(1, 2, 2)
            plt.boxplot(target_data.dropna())
            plt.title(f'{self.target_column} Box Plot')
            plt.ylabel(self.target_column)

            plt.tight_layout()
            plt.savefig(f'reports/chapter1/target_analysis_{self.target_column}.png', dpi=300, bbox_inches='tight')
            plt.show()
        else:
            print(f" Target Value Counts:")
            value_counts = target_data.value_counts()
            for value, count in value_counts.items():
                percentage = (count / len(target_data)) * 100
                print(f"  {value}: {count:,} ({percentage:.2f}%)")

    def chicago_taxi_specific_analysis(self):
        """
        Chicago taxi dataset specific analysis focusing on key columns:
        - trip_start_timestamp, trip_end_timestamp
        - fare, tips, trip_miles
        - pickup/dropoff locations
        """
        print("\n" + "=" * 80)
        print(" CHICAGO TAXI SPECIFIC ANALYSIS")
        print("=" * 80)

        # Key columns to focus on
        key_columns = {
            'timestamps': ['Trip Start Timestamp', 'Trip End Timestamp'],
            'financial': ['Fare', 'Tips', 'Tolls', 'Extras', 'Trip Total'],
            'trip_metrics': ['Trip Miles', 'Trip Seconds'],
            'locations': ['Pickup Community Area', 'Dropoff Community Area',
                          'Pickup Centroid Latitude', 'Pickup Centroid Longitude',
                          'Dropoff Centroid Latitude', 'Dropoff Centroid Longitude'],
            'service': ['Company', 'Taxi ID', 'Payment Type']
        }

        # Check which key columns exist in the dataset
        available_columns = {}
        for category, cols in key_columns.items():
            available_columns[category] = [col for col in cols if col in self.df.columns]

        print(" Available Key Columns:")
        for category, cols in available_columns.items():
            if cols:
                print(f"  {category.upper()}: {cols}")

        # 1. FARE ANALYSIS (Primary target)
        if 'Fare' in self.df.columns:
            print(f"\n FARE ANALYSIS")
            print("-" * 50)

            fare_data = self.df['Fare'].dropna()
            print(f"Fare Statistics:")
            print(f"  Mean: ${fare_data.mean():.2f}")
            print(f"  Median: ${fare_data.median():.2f}")
            print(f"  Min: ${fare_data.min():.2f}")
            print(f"  Max: ${fare_data.max():.2f}")
            print(f"  Std: ${fare_data.std():.2f}")

            # Fare distribution analysis
            negative_fares = (fare_data < 0).sum()
            zero_fares = (fare_data == 0).sum()
            high_fares = (fare_data > 100).sum()

            print(f"  Negative fares: {negative_fares:,} ({negative_fares / len(fare_data) * 100:.2f}%)")
            print(f"  Zero fares: {zero_fares:,} ({zero_fares / len(fare_data) * 100:.2f}%)")
            print(f"  High fares (>$100): {high_fares:,} ({high_fares / len(fare_data) * 100:.2f}%)")

            # Fare visualization
            plt.figure(figsize=(15, 5))

            plt.subplot(1, 3, 1)
            # Remove extreme outliers for better visualization
            fare_clean = fare_data[(fare_data > 0) & (fare_data < fare_data.quantile(0.99))]
            plt.hist(fare_clean, bins=50, alpha=0.7, edgecolor='black')
            plt.title('Fare Distribution (Cleaned)')
            plt.xlabel('Fare ($)')
            plt.ylabel('Frequency')

            plt.subplot(1, 3, 2)
            plt.boxplot(fare_clean)
            plt.title('Fare Box Plot')
            plt.ylabel('Fare ($)')

            plt.subplot(1, 3, 3)
            fare_percentiles = [fare_data.quantile(i / 100) for i in range(0, 101, 5)]
            plt.plot(range(0, 101, 5), fare_percentiles, marker='o')
            plt.title('Fare Percentiles')
            plt.xlabel('Percentile')
            plt.ylabel('Fare ($)')

            plt.tight_layout()
            plt.savefig('reports/chapter1/chicago_taxi_fare_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()

        # 2. TRIP METRICS ANALYSIS
        if 'Trip Miles' in self.df.columns:
            print(f"\n TRIP DISTANCE ANALYSIS")
            print("-" * 50)

            miles_data = self.df['Trip Miles'].dropna()
            print(f"Trip Miles Statistics:")
            print(f"  Mean: {miles_data.mean():.2f} miles")
            print(f"  Median: {miles_data.median():.2f} miles")
            print(f"  Max: {miles_data.max():.2f} miles")

            # Distance categories
            short_trips = (miles_data <= 2).sum()
            medium_trips = ((miles_data > 2) & (miles_data <= 10)).sum()
            long_trips = (miles_data > 10).sum()

            print(f"  Short trips (<=2 miles): {short_trips:,} ({short_trips / len(miles_data) * 100:.1f}%)")
            print(f"  Medium trips (2-10 miles): {medium_trips:,} ({medium_trips / len(miles_data) * 100:.1f}%)")
            print(f"  Long trips (>10 miles): {long_trips:,} ({long_trips / len(miles_data) * 100:.1f}%)")

        # 3. TIME ANALYSIS
        timestamp_cols = [col for col in ['Trip Start Timestamp', 'Trip End Timestamp']
                          if col in self.df.columns]

        if timestamp_cols:
            print(f"\n TEMPORAL PATTERNS ANALYSIS")
            print("-" * 50)

            for col in timestamp_cols:
                if not pd.api.types.is_datetime64_any_dtype(self.df[col]):
                    try:
                        self.df[col] = pd.to_datetime(self.df[col])
                    except:
                        continue

            if 'Trip Start Timestamp' in self.df.columns:
                start_times = pd.to_datetime(self.df['Trip Start Timestamp']).dropna()

                # Extract time features
                df_temp = pd.DataFrame({'datetime': start_times})
                df_temp['hour'] = df_temp['datetime'].dt.hour
                df_temp['day_of_week'] = df_temp['datetime'].dt.day_name()
                df_temp['month'] = df_temp['datetime'].dt.month

                # Peak hours analysis
                hourly_counts = df_temp['hour'].value_counts().sort_index()
                peak_hours = hourly_counts.nlargest(3)

                print(f"Peak Hours (Top 3):")
                for hour, count in peak_hours.items():
                    print(f"  {hour:02d}:00 - {count:,} trips")

                # Day of week patterns
                day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
                daily_counts = df_temp['day_of_week'].value_counts().reindex(day_order)
                busiest_day = daily_counts.idxmax()
                print(f"Busiest Day: {busiest_day} ({daily_counts[busiest_day]:,} trips)")

                # Temporal visualizations
                plt.figure(figsize=(15, 10))

                plt.subplot(2, 2, 1)
                hourly_counts.plot(kind='bar')
                plt.title('Trips by Hour of Day')
                plt.xlabel('Hour')
                plt.ylabel('Number of Trips')
                plt.xticks(rotation=45)

                plt.subplot(2, 2, 2)
                daily_counts.plot(kind='bar')
                plt.title('Trips by Day of Week')
                plt.xlabel('Day')
                plt.ylabel('Number of Trips')
                plt.xticks(rotation=45)

                plt.subplot(2, 2, 3)
                monthly_counts = df_temp['month'].value_counts().sort_index()
                monthly_counts.plot(kind='bar')
                plt.title('Trips by Month')
                plt.xlabel('Month')
                plt.ylabel('Number of Trips')

                plt.subplot(2, 2, 4)
                # Heatmap of hour vs day of week
                pivot_data = df_temp.groupby(['day_of_week', 'hour']).size().unstack(fill_value=0)
                pivot_data = pivot_data.reindex(day_order)
                sns.heatmap(pivot_data, cmap='YlOrRd', cbar_kws={'label': 'Number of Trips'})
                plt.title('Trip Patterns: Hour vs Day of Week')
                plt.xlabel('Hour of Day')
                plt.ylabel('Day of Week')

                plt.tight_layout()
                plt.savefig('reports/chapter1/chicago_taxi_temporal_analysis.png', dpi=300, bbox_inches='tight')
                plt.show()

        # 4. FARE vs DISTANCE RELATIONSHIP
        if 'Fare' in self.df.columns and 'Trip Miles' in self.df.columns:
            print(f"\n FARE vs DISTANCE ANALYSIS")
            print("-" * 50)

            # Calculate fare per mile
            valid_trips = self.df[(self.df['Fare'] > 0) & (self.df['Trip Miles'] > 0)].copy()
            valid_trips['fare_per_mile'] = valid_trips['Fare'] / valid_trips['Trip Miles']

            correlation = valid_trips['Fare'].corr(valid_trips['Trip Miles'])
            print(f"Fare-Distance Correlation: {correlation:.3f}")
            print(f"Average Fare per Mile: ${valid_trips['fare_per_mile'].mean():.2f}")
            print(f"Median Fare per Mile: ${valid_trips['fare_per_mile'].median():.2f}")

            # Detect pricing anomalies
            high_fare_per_mile = (valid_trips['fare_per_mile'] > 20).sum()
            low_fare_per_mile = (valid_trips['fare_per_mile'] < 1).sum()

            print(f"High fare per mile (>$20): {high_fare_per_mile:,} trips")
            print(f"Low fare per mile (<$1): {low_fare_per_mile:,} trips")

            # Fare vs distance visualization
            plt.figure(figsize=(15, 5))

            # Sample for visualization if too many points
            sample_size = min(10000, len(valid_trips))
            plot_data = valid_trips.sample(n=sample_size, random_state=42)

            plt.subplot(1, 3, 1)
            plt.scatter(plot_data['Trip Miles'], plot_data['Fare'], alpha=0.5, s=1)
            plt.xlabel('Trip Miles')
            plt.ylabel('Fare ($)')
            plt.title('Fare vs Distance')

            plt.subplot(1, 3, 2)
            # Remove extreme outliers for better visualization
            fare_per_mile_clean = valid_trips['fare_per_mile']
            fare_per_mile_clean = fare_per_mile_clean[
                (fare_per_mile_clean > 0.5) &
                (fare_per_mile_clean < fare_per_mile_clean.quantile(0.95))
                ]
            plt.hist(fare_per_mile_clean, bins=50, alpha=0.7, edgecolor='black')
            plt.xlabel('Fare per Mile ($)')
            plt.ylabel('Frequency')
            plt.title('Fare per Mile Distribution')

            plt.subplot(1, 3, 3)
            # Distance bins analysis
            valid_trips['distance_bin'] = pd.cut(valid_trips['Trip Miles'],
                                                 bins=[0, 2, 5, 10, 20, float('inf')],
                                                 labels=['0-2', '2-5', '5-10', '10-20', '20+'])
            bin_stats = valid_trips.groupby('distance_bin')['Fare'].agg(['mean', 'median']).round(2)
            bin_stats.plot(kind='bar')
            plt.title('Average Fare by Distance Range')
            plt.xlabel('Distance Range (miles)')
            plt.ylabel('Fare ($)')
            plt.xticks(rotation=45)
            plt.legend(['Mean', 'Median'])

            plt.tight_layout()
            plt.savefig('reports/chapter1/chicago_taxi_fare_distance_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()

        # 5. TIPS ANALYSIS
        if 'Tips' in self.df.columns and 'Fare' in self.df.columns:
            print(f"\n TIPS ANALYSIS")
            print("-" * 50)

            tips_data = self.df[(self.df['Fare'] > 0) & (self.df['Tips'] >= 0)].copy()
            tips_data['tip_percentage'] = (tips_data['Tips'] / tips_data['Fare']) * 100

            print(f"Tips Statistics:")
            print(f"  Average tip: ${tips_data['Tips'].mean():.2f}")
            print(f"  Average tip percentage: {tips_data['tip_percentage'].mean():.1f}%")
            print(
                f"  Trips with tips: {(tips_data['Tips'] > 0).sum():,} ({(tips_data['Tips'] > 0).sum() / len(tips_data) * 100:.1f}%)")

            # Tip ranges
            no_tip = (tips_data['Tips'] == 0).sum()
            standard_tip = ((tips_data['tip_percentage'] >= 15) & (tips_data['tip_percentage'] <= 25)).sum()
            generous_tip = (tips_data['tip_percentage'] > 25).sum()

            print(f"  No tip: {no_tip:,} ({no_tip / len(tips_data) * 100:.1f}%)")
            print(f"  Standard tip (15-25%): {standard_tip:,} ({standard_tip / len(tips_data) * 100:.1f}%)")
            print(f"  Generous tip (>25%): {generous_tip:,} ({generous_tip / len(tips_data) * 100:.1f}%)")

        # 6. LOCATION ANALYSIS (if available)
        location_cols = [col for col in ['Pickup Community Area', 'Dropoff Community Area']
                         if col in self.df.columns]

        if location_cols:
            print(f"\n LOCATION ANALYSIS")
            print("-" * 50)

            for col in location_cols:
                top_locations = self.df[col].value_counts().head(5)
                print(f"Top 5 {col.replace('_', ' ').title()}:")
                for location, count in top_locations.items():
                    percentage = (count / len(self.df)) * 100
                    print(f"  {location}: {count:,} trips ({percentage:.1f}%)")
                print()

        # 7. PAYMENT TYPE ANALYSIS
        if 'Payment Type' in self.df.columns:
            print(f"\n PAYMENT TYPE ANALYSIS")
            print("-" * 50)

            payment_stats = self.df['Payment Type'].value_counts()
            for payment_type, count in payment_stats.items():
                percentage = (count / len(self.df)) * 100
                print(f"  {payment_type}: {count:,} ({percentage:.1f}%)")

            # Payment type vs tips relationship
            if 'Tips' in self.df.columns:
                payment_tip_stats = self.df.groupby('Payment Type')['Tips'].agg(['mean', 'median']).round(2)
                print(f"\nAverage Tips by Payment Type:")
                for payment_type, row in payment_tip_stats.iterrows():
                    print(f"  {payment_type}: Mean=${row['mean']:.2f}, Median=${row['median']:.2f}")

    def generate_report(self, save_to_file: bool = True) -> str:
        """Generate a comprehensive EDA report."""
        print("\n" + "=" * 80)
        print(" GENERATING COMPREHENSIVE EDA REPORT")
        print("=" * 80)

        # Run all analyses
        overview = self.dataset_overview()
        self.missing_values_analysis()
        self.numeric_analysis()
        self.categorical_analysis()
        self.datetime_analysis()
        issues = self.data_quality_checks()
        self.target_analysis()

        # Chicago taxi specific analysis
        self.chicago_taxi_specific_analysis()

        # Generate summary
        print("\n" + "=" * 80)
        print(" SUMMARY REPORT")
        print("=" * 80)

        summary = f"""
COMPREHENSIVE EDA SUMMARY
==========================

Dataset Overview:
- Shape: {overview['shape'][0]:,} rows x {overview['shape'][1]} columns
- Memory Usage: {overview['memory_usage_mb']:.2f} MB
- Missing Values: {overview['missing_values_total']:,}
- Duplicate Rows: {overview['duplicate_rows']:,}

Column Types:
- Numeric: {len(self.numeric_columns)} columns
- Categorical: {len(self.categorical_columns)} columns  
- Datetime: {len(self.datetime_columns)} columns
- Boolean: {len(self.boolean_columns)} columns

Data Quality Issues: {len(issues)}
{chr(10).join(issues) if issues else " No major issues detected"}

Recommendations:
"""

        recommendations = []
        if overview['missing_values_total'] > 0:
            recommendations.append("- Address missing values through imputation or removal")
        if overview['duplicate_rows'] > 0:
            recommendations.append("- Consider removing duplicate rows")
        if len([col for col in self.numeric_columns if self.df[col].nunique() == len(self.df)]) > 0:
            recommendations.append("- Remove ID columns before modeling")
        if any('extremely large values' in issue for issue in issues):
            recommendations.append("- Investigate and handle outliers")
        if not recommendations:
            recommendations.append("- Dataset appears to be in good condition for analysis")

        summary += "\n".join(recommendations)

        print(summary)

        # if save_to_file:
        #     with open('reports/chapter1/eda_report.txt', 'w') as f:
        #         f.write(summary)
        #     print(f"\n Report saved to: eda_report.txt")

        return summary


def analyze_chicago_taxi_data():
    """
    Analyze Chicago taxi dataset using comprehensive EDA with focus on key columns:
    - Trip Start Timestamp, Trip End Timestamp (temporal patterns)
    - Fare, Tips (financial analysis and target prediction)
    - Trip Miles (distance analysis)
    - Pickup/Dropoff Community Areas (geographic patterns)
    """
    print("CHICAGO TAXI DATA - COMPREHENSIVE EDA")
    print("=" * 80)
    print("Focusing on key columns for fare prediction:")
    print("   - Trip Start Timestamp, Trip End Timestamp")
    print("   - Fare, Tips, Trip Miles")
    print("   - Pickup/Dropoff Community Areas")
    print("=" * 80)

    # Try to load the dataset
    file_paths = [
        "chicago_taxi_2021_complete.csv"
    ]

    df = None
    for file_path in file_paths:
        if os.path.exists(file_path):
            print(f" Loading dataset from: {file_path}")
            df = pd.read_csv(file_path)
            break

    if df is None:
        print("No Chicago taxi dataset found!")
        print("Please run download_file.py first to download the data.")
        return

    # # Use a sample for demonstration if dataset is very large
    # if len(df) > 100000:
    #     print(f" Dataset is large ({len(df):,} rows). Using sample of 50,000 rows for EDA.")
    #     df = df.sample(n=50000, random_state=42)

    # Perform comprehensive EDA with Chicago taxi specific analysis
    eda = ComprehensiveEDA(df, target_column='Fare')
    report = eda.generate_report()

    print("\n" + "=" * 80)
    print(" CHICAGO TAXI INSIGHTS SUMMARY")
    print("=" * 80)
    print(" Comprehensive EDA completed!")
    print(" Generated analysis includes:")
    print("   - General dataset overview and quality checks")
    print("   - Chicago taxi specific fare prediction insights")
    print("   - Temporal patterns and peak usage times")
    print("   - Fare vs distance relationships")
    print("   - Tips analysis and payment patterns")
    print("   - Location and geographic analysis")
    print("   - Data quality issues and recommendations")

    return eda


if __name__ == "__main__":
    analyze_chicago_taxi_data()
