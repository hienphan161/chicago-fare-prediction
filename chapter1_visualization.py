#!/usr/bin/env python3
"""
Chicago Taxi Data Visualization Module
=====================================

This module provides specialized visualization functions for:
1. Outlier detection and visualization in taxi fare data
2. Time series analysis for taxi demand patterns (hourly, daily, monthly)

Key Functions:
- detect_fare_outliers(): Multiple outlier detection methods
- visualize_outliers(): Comprehensive outlier visualizations
- analyze_temporal_demand(): Time series demand analysis
- plot_demand_patterns(): Hourly, daily, monthly demand plots
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from scipy import stats
import warnings
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import os

# Configure plotting
plt.style.use('default')
sns.set_palette("husl")
warnings.filterwarnings('ignore')


class TaxiDataVisualizer:
    """
    Comprehensive visualization toolkit for Chicago taxi data analysis.
    Focuses on outlier detection and temporal demand patterns.
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize visualizer with taxi data.
        
        Args:
            df: DataFrame containing Chicago taxi data
        """
        self.df = df.copy()
        self.outliers_info = {}
        
    def detect_fare_outliers(self, methods: List[str] = None) -> Dict:
        """
        Detect outliers in fare data using multiple methods.
        
        Args:
            methods: List of detection methods to use
                    ['iqr', 'zscore', 'isolation_forest', 'modified_zscore']
        
        Returns:
            Dictionary with outlier indices for each method
        """
        if methods is None:
            methods = ['iqr', 'zscore', 'isolation_forest', 'modified_zscore']
        
        print(" DETECTING FARE OUTLIERS")
        print("=" * 50)
        
        if 'Fare' not in self.df.columns:
            print(" 'Fare' column not found!")
            return {}
        
        fare_data = self.df['Fare'].dropna()
        outliers = {}
        
        # 1. IQR Method
        if 'iqr' in methods:
            Q1 = fare_data.quantile(0.25)
            Q3 = fare_data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            iqr_outliers = fare_data[(fare_data < lower_bound) | (fare_data > upper_bound)].index
            outliers['iqr'] = iqr_outliers
            
            print(f" IQR Method:")
            print(f"   Lower bound: ${lower_bound:.2f}")
            print(f"   Upper bound: ${upper_bound:.2f}")
            print(f"   Outliers: {len(iqr_outliers):,} ({len(iqr_outliers)/len(fare_data)*100:.2f}%)")
        
        # 2. Z-Score Method
        if 'zscore' in methods:
            z_scores = np.abs(stats.zscore(fare_data))
            z_threshold = 3
            zscore_outliers = fare_data[z_scores > z_threshold].index
            outliers['zscore'] = zscore_outliers
            
            print(f"\n Z-Score Method (threshold: {z_threshold}):")
            print(f"   Outliers: {len(zscore_outliers):,} ({len(zscore_outliers)/len(fare_data)*100:.2f}%)")
        
        # 3. Modified Z-Score Method
        if 'modified_zscore' in methods:
            median = np.median(fare_data)
            mad = np.median(np.abs(fare_data - median))
            modified_z_scores = 0.6745 * (fare_data - median) / mad
            modified_threshold = 3.5
            
            modified_outliers = fare_data[np.abs(modified_z_scores) > modified_threshold].index
            outliers['modified_zscore'] = modified_outliers
            
            print(f"\n Modified Z-Score Method (threshold: {modified_threshold}):")
            print(f"   Outliers: {len(modified_outliers):,} ({len(modified_outliers)/len(fare_data)*100:.2f}%)")
        
                 # 4. Isolation Forest
        if 'isolation_forest' in methods:
            # Prepare features for isolation forest
            features = ['Fare']
            if 'Trip Miles' in self.df.columns:
                features.append('Trip Miles')
            if 'Trip Seconds' in self.df.columns:
                features.append('Trip Seconds')
            
            feature_data = self.df[features].dropna()
            
            if len(feature_data) > 0:
                scaler = StandardScaler()
                feature_scaled = scaler.fit_transform(feature_data)
                
                iso_forest = IsolationForest(contamination=0.1, random_state=42)
                outlier_labels = iso_forest.fit_predict(feature_scaled)
                
                iso_outliers = feature_data[outlier_labels == -1].index
                outliers['isolation_forest'] = iso_outliers
                
                print(f"\n Isolation Forest Method:")
                print(f"   Features used: {features}")
                print(f"   Outliers: {len(iso_outliers):,} ({len(iso_outliers)/len(feature_data)*100:.2f}%)")
        
        self.outliers_info = outliers
        return outliers
    
    def visualize_outliers(self, methods: List[str] = None, save_plots: bool = True):
        """
        Create comprehensive visualizations for detected outliers.
        
        Args:
            methods: List of methods to visualize
            save_plots: Whether to save plots to files
        """
        if not self.outliers_info:
            print(" No outliers detected yet. Running detection first...")
            self.detect_fare_outliers(methods)
        
        if not self.outliers_info:
            print(" No outlier data available for visualization")
            return
        
        print("\n VISUALIZING FARE OUTLIERS")
        print("=" * 50)
        
        fare_data = self.df['Fare'].dropna()
        
        # Create comprehensive outlier visualization
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('Chicago Taxi Fare Outlier Analysis', fontsize=16, fontweight='bold')
        
        # 1. Box plot with outliers
        ax1 = axes[0, 0]
        box_data = fare_data[fare_data <= fare_data.quantile(0.99)]  # Remove extreme outliers for better viz
        ax1.boxplot(box_data, vert=True)
        ax1.set_title('Fare Distribution (Box Plot)')
        ax1.set_ylabel('Fare ($)')
        ax1.grid(True, alpha=0.3)
        
        # 2. Histogram with outlier boundaries
        ax2 = axes[0, 1]
        ax2.hist(fare_data[fare_data <= fare_data.quantile(0.99)], bins=50, alpha=0.7, edgecolor='black')
        
        # Add outlier boundaries if IQR method was used
        if 'iqr' in self.outliers_info:
            Q1 = fare_data.quantile(0.25)
            Q3 = fare_data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            ax2.axvline(lower_bound, color='red', linestyle='--', label=f'Lower bound: ${lower_bound:.2f}')
            ax2.axvline(upper_bound, color='red', linestyle='--', label=f'Upper bound: ${upper_bound:.2f}')
            ax2.legend()
        
        ax2.set_title('Fare Distribution with Outlier Boundaries')
        ax2.set_xlabel('Fare ($)')
        ax2.set_ylabel('Frequency')
        ax2.grid(True, alpha=0.3)
        
        # 3. Outlier comparison by method
        ax3 = axes[0, 2]
        outlier_counts = {method: len(outliers) for method, outliers in self.outliers_info.items()}
        methods_list = list(outlier_counts.keys())
        counts = list(outlier_counts.values())
        
        bars = ax3.bar(methods_list, counts, alpha=0.7)
        ax3.set_title('Outliers by Detection Method')
        ax3.set_ylabel('Number of Outliers')
        ax3.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(counts)*0.01,
                    f'{count:,}', ha='center', va='bottom')
        
        # 4. Fare vs Trip Miles (if available) with outliers highlighted
        ax4 = axes[1, 0]
        if 'Trip Miles' in self.df.columns:
            # Sample data for visualization
            sample_size = min(10000, len(self.df))
            sample_df = self.df.sample(n=sample_size, random_state=42)
            
            # Plot normal points
            ax4.scatter(sample_df['Trip Miles'], sample_df['Fare'], alpha=0.5, s=1, label='Normal')
            
            # Highlight outliers if IQR method was used
            if 'iqr' in self.outliers_info:
                outlier_indices = self.outliers_info['iqr']
                outlier_data = self.df.loc[outlier_indices]
                if len(outlier_data) > 0:
                    ax4.scatter(outlier_data['Trip Miles'], outlier_data['Fare'], 
                              color='red', s=3, alpha=0.8, label='IQR Outliers')
            
            ax4.set_xlabel('Trip Miles')
            ax4.set_ylabel('Fare ($)')
            ax4.set_title('Fare vs Distance (Outliers Highlighted)')
            ax4.legend()
        else:
            ax4.text(0.5, 0.5, 'Trip miles data\nnot available', ha='center', va='center', 
                    transform=ax4.transAxes, fontsize=12)
            ax4.set_title('Fare vs Distance')
        
        # 5. Percentile analysis
        ax5 = axes[1, 1]
        percentiles = np.arange(90, 100.1, 0.5)
        fare_percentiles = [fare_data.quantile(p/100) for p in percentiles]
        
        ax5.plot(percentiles, fare_percentiles, marker='o', linewidth=2)
        ax5.set_title('High Fare Percentiles (90th-100th)')
        ax5.set_xlabel('Percentile')
        ax5.set_ylabel('Fare ($)')
        ax5.grid(True, alpha=0.3)
        
        # Add annotations for key percentiles
        for p in [95, 99, 99.9]:
            if p <= max(percentiles):
                value = fare_data.quantile(p/100)
                ax5.annotate(f'{p}th: ${value:.2f}', 
                           xy=(p, value), xytext=(p-1, value+max(fare_percentiles)*0.05),
                           arrowprops=dict(arrowstyle='->', alpha=0.6))
        
        # 6. Outlier summary statistics
        ax6 = axes[1, 2]
        ax6.axis('off')
        
        # Create summary text
        summary_text = "OUTLIER DETECTION SUMMARY\n" + "="*30 + "\n\n"
        
        for method, outlier_indices in self.outliers_info.items():
            if len(outlier_indices) > 0:
                outlier_fares = self.df.loc[outlier_indices, 'Fare']
                summary_text += f"{method.upper()}:\n"
                summary_text += f"  Count: {len(outlier_indices):,}\n"
                summary_text += f"  Percentage: {len(outlier_indices)/len(fare_data)*100:.2f}%\n"
                summary_text += f"  Min fare: ${outlier_fares.min():.2f}\n"
                summary_text += f"  Max fare: ${outlier_fares.max():.2f}\n"
                summary_text += f"  Mean fare: ${outlier_fares.mean():.2f}\n\n"
        
        # Recommendations
        summary_text += "RECOMMENDATIONS:\n"
        summary_text += "- Investigate fares > 99th percentile\n"
        summary_text += "- Remove negative fares\n"
        summary_text += "- Cap extreme outliers for modeling\n"
        summary_text += "- Check trip_miles correlation\n"
        
        ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig('reports/chapter1/taxi_fare_outlier_analysis.png', dpi=300, bbox_inches='tight')
            print(f" Saved: taxi_fare_outlier_analysis.png")
        
        plt.show()
    
    def analyze_temporal_demand(self, time_column: str = 'Trip Start Timestamp') -> Dict:
        """
        Analyze taxi demand patterns over time.
        
        Args:
            time_column: Column name containing timestamp data
            
        Returns:
            Dictionary with temporal analysis results
        """
        print("\n ANALYZING TEMPORAL DEMAND PATTERNS")
        print("=" * 50)
        
        if time_column not in self.df.columns:
            print(f" '{time_column}' column not found!")
            return {}
        
        # Convert to datetime if needed
        if not pd.api.types.is_datetime64_any_dtype(self.df[time_column]):
            try:
                self.df[time_column] = pd.to_datetime(self.df[time_column])
            except:
                print(f" Could not convert '{time_column}' to datetime")
                return {}
        
        # Extract temporal features
        time_data = self.df[time_column].dropna()
        
        df_temp = pd.DataFrame({
            'datetime': time_data,
            'year': time_data.dt.year,
            'month': time_data.dt.month,
            'day': time_data.dt.day,
            'hour': time_data.dt.hour,
            'day_of_week': time_data.dt.day_name(),
            'day_of_week_num': time_data.dt.dayofweek,
            'is_weekend': time_data.dt.dayofweek.isin([5, 6])
        })
        
        # Calculate demand metrics
        analysis_results = {}
        
        # Hourly demand
        hourly_demand = df_temp['hour'].value_counts().sort_index()
        peak_hour = hourly_demand.idxmax()
        low_hour = hourly_demand.idxmin()
        
        analysis_results['hourly'] = {
            'demand': hourly_demand,
            'peak_hour': peak_hour,
            'peak_count': hourly_demand[peak_hour],
            'low_hour': low_hour,
            'low_count': hourly_demand[low_hour]
        }
        
        print(f" HOURLY PATTERNS:")
        print(f"   Peak hour: {peak_hour:02d}:00 ({hourly_demand[peak_hour]:,} trips)")
        print(f"   Lowest hour: {low_hour:02d}:00 ({hourly_demand[low_hour]:,} trips)")
        print(f"   Peak/Low ratio: {hourly_demand[peak_hour]/hourly_demand[low_hour]:.1f}x")
        
        # Daily demand (day of week)
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        daily_demand = df_temp['day_of_week'].value_counts().reindex(day_order)
        busiest_day = daily_demand.idxmax()
        slowest_day = daily_demand.idxmin()
        
        analysis_results['daily'] = {
            'demand': daily_demand,
            'busiest_day': busiest_day,
            'busiest_count': daily_demand[busiest_day],
            'slowest_day': slowest_day,
            'slowest_count': daily_demand[slowest_day]
        }
        
        print(f"\n DAILY PATTERNS:")
        print(f"   Busiest day: {busiest_day} ({daily_demand[busiest_day]:,} trips)")
        print(f"   Slowest day: {slowest_day} ({daily_demand[slowest_day]:,} trips)")
        
        # Weekend vs Weekday
        weekend_avg = df_temp[df_temp['is_weekend']].groupby('hour').size().mean()
        weekday_avg = df_temp[~df_temp['is_weekend']].groupby('hour').size().mean()
        
        print(f"   Weekend avg per hour: {weekend_avg:.0f} trips")
        print(f"   Weekday avg per hour: {weekday_avg:.0f} trips")
        
        # Monthly demand
        monthly_demand = df_temp['month'].value_counts().sort_index()
        peak_month = monthly_demand.idxmax()
        low_month = monthly_demand.idxmin()
        
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        analysis_results['monthly'] = {
            'demand': monthly_demand,
            'peak_month': peak_month,
            'peak_count': monthly_demand[peak_month],
            'low_month': low_month,
            'low_count': monthly_demand[low_month]
        }
        
        print(f"\n MONTHLY PATTERNS:")
        print(f"   Peak month: {month_names[peak_month-1]} ({monthly_demand[peak_month]:,} trips)")
        print(f"   Low month: {month_names[low_month-1]} ({monthly_demand[low_month]:,} trips)")
        
        return analysis_results
    
    def plot_demand_patterns(self, analysis_results: Dict = None, save_plots: bool = True):
        """
        Create comprehensive time series plots for demand patterns.
        
        Args:
            analysis_results: Results from analyze_temporal_demand()
            save_plots: Whether to save plots to files
        """
        if analysis_results is None:
            print(" No analysis results provided. Running temporal analysis first...")
            analysis_results = self.analyze_temporal_demand()
        
        if not analysis_results:
            print(" No temporal analysis data available")
            return
        
        print("\n CREATING DEMAND PATTERN VISUALIZATIONS")
        print("=" * 50)
        
        # Create comprehensive temporal visualization
        fig, axes = plt.subplots(3, 2, figsize=(16, 18))
        fig.suptitle('Chicago Taxi Demand Patterns Analysis', fontsize=16, fontweight='bold')
        
        # 1. Hourly demand pattern
        ax1 = axes[0, 0]
        hourly_data = analysis_results['hourly']['demand']
        ax1.plot(hourly_data.index, hourly_data.values, marker='o', linewidth=3, markersize=6)
        ax1.fill_between(hourly_data.index, hourly_data.values, alpha=0.3)
        
        # Highlight peak hours
        peak_hour = analysis_results['hourly']['peak_hour']
        ax1.axvline(peak_hour, color='red', linestyle='--', alpha=0.7, label=f'Peak: {peak_hour:02d}:00')
        
        ax1.set_title('Taxi Demand by Hour of Day')
        ax1.set_xlabel('Hour of Day')
        ax1.set_ylabel('Number of Trips')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        ax1.set_xticks(range(0, 24, 2))
        
        # 2. Daily demand pattern (day of week)
        ax2 = axes[0, 1]
        daily_data = analysis_results['daily']['demand']
        colors = ['skyblue' if day not in ['Saturday', 'Sunday'] else 'lightcoral' 
                 for day in daily_data.index]
        
        bars = ax2.bar(range(len(daily_data)), daily_data.values, color=colors, alpha=0.8)
        ax2.set_title('Taxi Demand by Day of Week')
        ax2.set_xlabel('Day of Week')
        ax2.set_ylabel('Number of Trips')
        ax2.set_xticks(range(len(daily_data)))
        ax2.set_xticklabels([day[:3] for day in daily_data.index], rotation=45)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, value in zip(bars, daily_data.values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(daily_data)*0.01,
                    f'{value:,}', ha='center', va='bottom', fontsize=9)
        
        # 3. Monthly demand pattern
        ax3 = axes[1, 0]
        monthly_data = analysis_results['monthly']['demand']
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        ax3.plot(monthly_data.index, monthly_data.values, marker='o', linewidth=3, markersize=8)
        ax3.fill_between(monthly_data.index, monthly_data.values, alpha=0.3)
        
        # Highlight peak month
        peak_month = analysis_results['monthly']['peak_month']
        ax3.axvline(peak_month, color='red', linestyle='--', alpha=0.7, 
                   label=f'Peak: {month_names[peak_month-1]}')
        
        ax3.set_title('Taxi Demand by Month')
        ax3.set_xlabel('Month')
        ax3.set_ylabel('Number of Trips')
        ax3.set_xticks(monthly_data.index)
        ax3.set_xticklabels([month_names[i-1] for i in monthly_data.index], rotation=45)
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        # 4. Hourly heatmap (hour vs day of week)
        ax4 = axes[1, 1]
        
        # Create pivot table for heatmap
        time_data = pd.to_datetime(self.df['Trip Start Timestamp']).dropna()
        df_temp = pd.DataFrame({
            'hour': time_data.dt.hour,
            'day_of_week': time_data.dt.day_name()
        })
        
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        pivot_data = df_temp.groupby(['day_of_week', 'hour']).size().unstack(fill_value=0)
        pivot_data = pivot_data.reindex(day_order)
        
        sns.heatmap(pivot_data, cmap='YlOrRd', cbar_kws={'label': 'Number of Trips'}, ax=ax4)
        ax4.set_title('Demand Heatmap: Hour vs Day of Week')
        ax4.set_xlabel('Hour of Day')
        ax4.set_ylabel('Day of Week')
        
        # 5. Weekend vs Weekday comparison
        ax5 = axes[2, 0]
        
        # Calculate hourly averages for weekend vs weekday
        df_temp['is_weekend'] = time_data.dt.dayofweek.isin([5, 6])
        weekend_hourly = df_temp[df_temp['is_weekend']].groupby('hour').size()
        weekday_hourly = df_temp[~df_temp['is_weekend']].groupby('hour').size()
        
        # Normalize by number of days
        weekend_hourly = weekend_hourly / 2  # 2 weekend days
        weekday_hourly = weekday_hourly / 5  # 5 weekdays
        
        ax5.plot(weekend_hourly.index, weekend_hourly.values, 
                marker='o', label='Weekend', linewidth=3)
        ax5.plot(weekday_hourly.index, weekday_hourly.values, 
                marker='s', label='Weekday', linewidth=3)
        
        ax5.set_title('Weekend vs Weekday Demand Patterns')
        ax5.set_xlabel('Hour of Day')
        ax5.set_ylabel('Average Trips per Day')
        ax5.grid(True, alpha=0.3)
        ax5.legend()
        ax5.set_xticks(range(0, 24, 2))
        
        # 6. Summary statistics
        ax6 = axes[2, 1]
        ax6.axis('off')
        
        # Create summary text
        summary_text = "TEMPORAL DEMAND INSIGHTS\n" + "="*30 + "\n\n"
        
        # Peak insights
        peak_hour = analysis_results['hourly']['peak_hour']
        peak_count = analysis_results['hourly']['peak_count']
        low_hour = analysis_results['hourly']['low_hour']
        low_count = analysis_results['hourly']['low_count']
        
        summary_text += f"HOURLY PATTERNS:\n"
        summary_text += f"- Peak: {peak_hour:02d}:00 ({peak_count:,} trips)\n"
        summary_text += f"- Low: {low_hour:02d}:00 ({low_count:,} trips)\n"
        summary_text += f"- Peak/Low ratio: {peak_count/low_count:.1f}x\n\n"
        
        busiest_day = analysis_results['daily']['busiest_day']
        busiest_count = analysis_results['daily']['busiest_count']
        slowest_day = analysis_results['daily']['slowest_day']
        slowest_count = analysis_results['daily']['slowest_count']
        
        summary_text += f"DAILY PATTERNS:\n"
        summary_text += f"- Busiest: {busiest_day} ({busiest_count:,})\n"
        summary_text += f"- Slowest: {slowest_day} ({slowest_count:,})\n\n"
        
        peak_month = analysis_results['monthly']['peak_month']
        peak_month_count = analysis_results['monthly']['peak_count']
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        summary_text += f"MONTHLY PATTERNS:\n"
        summary_text += f"- Peak: {month_names[peak_month-1]} ({peak_month_count:,})\n\n"
        
        summary_text += "KEY INSIGHTS:\n"
        summary_text += "- Clear rush hour patterns\n"
        summary_text += "- Weekend vs weekday differences\n"
        summary_text += "- Seasonal demand variations\n"
        summary_text += "- Peak/off-peak pricing opportunities\n"
        
        ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes, fontsize=11,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig('reports/chapter1/taxi_demand_temporal_analysis.png', dpi=300, bbox_inches='tight')
            print(f" Saved: taxi_demand_temporal_analysis.png")
        
        plt.show()


def load_taxi_data() -> pd.DataFrame:
    """Load Chicago taxi data from available files."""
    file_paths = [
        "chicago_taxi_2021_complete.csv",
        "chicago_taxi_2021_sample.csv",
        "chicago_taxi_2021_exploration.csv"
    ]
    
    for file_path in file_paths:
        if os.path.exists(file_path):
            print(f" Loading data from: {file_path}")
            df = pd.read_csv(file_path)
            print(f" Loaded {len(df):,} rows x {df.shape[1]} columns")
            return df
    
    print(" No Chicago taxi data files found!")
    print("Please run download_file.py first to download the data.")
    return None


def demo_outlier_detection():
    """Demonstrate outlier detection capabilities."""
    print(" OUTLIER DETECTION DEMO")
    print("=" * 60)
    
    df = load_taxi_data()
    if df is None:
        return
    
    # # Use sample for faster processing
    # if len(df) > 100000:
    #     df = df.sample(n=100000, random_state=42)
    #     print(f" Using sample of {len(df):,} rows for demo")
    
    # Initialize visualizer
    visualizer = TaxiDataVisualizer(df)
    
    # Detect outliers using all methods
    outliers = visualizer.detect_fare_outliers()
    
    # Visualize outliers
    visualizer.visualize_outliers()
    
    return outliers


def demo_temporal_analysis():
    """Demonstrate temporal demand analysis."""
    print("\n TEMPORAL ANALYSIS DEMO")
    print("=" * 60)
    
    df = load_taxi_data()
    if df is None:
        return
    
    # # Use sample for faster processing
    # if len(df) > 100000:
    #     df = df.sample(n=100000, random_state=42)
    #     print(f" Using sample of {len(df):,} rows for demo")
    
    # Initialize visualizer
    visualizer = TaxiDataVisualizer(df)
    
    # Analyze temporal patterns
    analysis_results = visualizer.analyze_temporal_demand()
    
    # Create visualizations
    visualizer.plot_demand_patterns(analysis_results)
    
    return analysis_results


def main():
    """Main demonstration function."""
    print(" CHICAGO TAXI VISUALIZATION MODULE")
    print("=" * 70)
    print("This module provides:")
    print("1.  Outlier detection and visualization for fare data")
    print("2.  Time series analysis for demand patterns")
    print("=" * 70)
    
    # Run outlier detection demo
    outliers = demo_outlier_detection()
    
    # Run temporal analysis demo
    analysis_results = demo_temporal_analysis()
    
    print("\n VISUALIZATION MODULE DEMO COMPLETE!")
    print("=" * 70)
    print(" Generated files:")
    print("   - taxi_fare_outlier_analysis.png")
    print("   - taxi_demand_temporal_analysis.png")
    print("\n Use these insights for:")
    print("   - Data cleaning and preprocessing")
    print("   - Feature engineering for ML models")
    print("   - Business intelligence and planning")
    print("   - Fare prediction model development")


if __name__ == "__main__":
    main()
