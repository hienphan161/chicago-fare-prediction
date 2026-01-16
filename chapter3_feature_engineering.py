#!/usr/bin/env python3
"""
MISSION 3.1: FEATURE ENGINEERING PIPELINE
=========================================

Goal: Create features that capture fare patterns
Your model is only as good as your features.

This script implements a comprehensive feature engineering pipeline that transforms
raw Chicago taxi data into ML-ready features for fare prediction.

Feature Categories:
1. Temporal features (hour, day, rush hours)
2. Trip characteristics (distance, duration, speed)
3. Location intelligence (community areas, geographic patterns)
4. Interaction features (combinations of above)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import json

# Configure settings
warnings.filterwarnings('ignore')
plt.style.use('default')

print(" MISSION 3.1: FEATURE ENGINEERING PIPELINE")
print("=" * 60)

class FeatureEngineer:
    """
    Comprehensive feature engineering pipeline for Chicago taxi fare prediction.
    
    Transforms raw taxi trip data into ML-ready features that capture:
    - Temporal patterns
    - Trip characteristics  
    - Location intelligence
    - Feature interactions
    """
    
    def __init__(self, verbose=True):
        """
        Initialize the feature engineering pipeline.
        
        Args:
            verbose (bool): Whether to print progress information
        """
        self.verbose = verbose
        self.feature_names = []
        self.scalers = {}
        self.encoders = {}
        self.feature_importance = {}
        
        if self.verbose:
            print(" Initializing Feature Engineering Pipeline...")
    
    def load_data(self, file_path="chicago_taxi_2021_complete.csv"):
        """
        Load and validate Chicago taxi dataset.
        
        Args:
            file_path (str): Path to the CSV file
            
        Returns:
            pd.DataFrame: Loaded and validated dataset
        """
        try:
            if self.verbose:
                print(f" Loading data from: {file_path}")
            
            df = pd.read_csv(file_path)
            df = df[:100000]
            
            if self.verbose:
                print(f" Loaded {len(df):,} taxi trips")
                print(f" Dataset shape: {df.shape}")
            
            # Basic data validation
            required_columns = [
                'Trip Start Timestamp', 'Trip End Timestamp', 'Trip Seconds', 
                'Trip Miles', 'Fare', 'Tips', 'Pickup Community Area', 
                'Dropoff Community Area', 'Payment Type'
            ]
            
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")
            
            # Clean data
            original_size = len(df)
            df = df[df['Fare'] > 0]  # Remove zero fares
            df = df[df['Trip Miles'] > 0]  # Remove zero distance
            df = df[df['Trip Seconds'] > 0]  # Remove zero duration
            df = df[df['Trip Seconds'] < 86400]  # Remove trips > 24 hours
            df = df[df['Trip Miles'] < 1000]  # Remove extremely long trips
            
            if self.verbose:
                removed = original_size - len(df)
                print(f" Cleaned data: removed {removed:,} invalid trips ({removed/original_size*100:.1f}%)")
                print(f" Final dataset: {len(df):,} valid trips")
            
            return df
            
        except FileNotFoundError:
            print(f" Error: {file_path} not found!")
            print("Please ensure the data file is in the correct location.")
            return None
        except Exception as e:
            print(f" Error loading data: {e}")
            return None
    
    def create_temporal_features(self, df):
        """
        Create comprehensive temporal features that capture time-based fare patterns.
        
        Args:
            df (pd.DataFrame): Input dataframe with timestamp columns
            
        Returns:
            pd.DataFrame: Dataframe with added temporal features
        """
        if self.verbose:
            print("\n Creating temporal features...")
        
        df = df.copy()
        
        # Convert timestamps
        df['trip_start'] = pd.to_datetime(df['Trip Start Timestamp'])
        df['trip_end'] = pd.to_datetime(df['Trip End Timestamp'])
        
        # Basic time components
        df['hour'] = df['trip_start'].dt.hour
        df['day_of_week'] = df['trip_start'].dt.dayofweek  # 0=Monday, 6=Sunday
        df['day_of_month'] = df['trip_start'].dt.day
        df['month'] = df['trip_start'].dt.month
        df['quarter'] = df['trip_start'].dt.quarter
        df['year'] = df['trip_start'].dt.year
        
        # Derived temporal features
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_monday'] = (df['day_of_week'] == 0).astype(int)
        df['is_friday'] = (df['day_of_week'] == 4).astype(int)
        
        # Rush hour patterns (based on strategic analysis insights)
        df['is_morning_rush'] = ((df['hour'] >= 7) & (df['hour'] <= 9)).astype(int)
        df['is_evening_rush'] = ((df['hour'] >= 16) & (df['hour'] <= 18)).astype(int)
        df['is_lunch_rush'] = ((df['hour'] >= 11) & (df['hour'] <= 13)).astype(int)
        df['is_peak_hour'] = (df['is_morning_rush'] | df['is_evening_rush']).astype(int)
        df['is_late_night'] = ((df['hour'] >= 22) | (df['hour'] <= 4)).astype(int)
        
        # Business hours and special periods
        df['is_business_hours'] = ((df['hour'] >= 9) & (df['hour'] <= 17)).astype(int)
        df['is_prime_time'] = ((df['hour'] >= 18) & (df['hour'] <= 22)).astype(int)
        
        # Time period categories
        def categorize_time_period(hour):
            if 5 <= hour < 9:
                return 'morning_rush'
            elif 9 <= hour < 11:
                return 'mid_morning'
            elif 11 <= hour < 14:
                return 'lunch'
            elif 14 <= hour < 16:
                return 'afternoon'
            elif 16 <= hour < 19:
                return 'evening_rush'
            elif 19 <= hour < 22:
                return 'evening'
            elif 22 <= hour or hour < 5:
                return 'late_night'
            else:
                return 'early_morning'
        
        df['time_period'] = df['hour'].apply(categorize_time_period)
        
        # Cyclical encoding for hour (preserves circular nature)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        # Cyclical encoding for day of week
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # Cyclical encoding for month
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        temporal_features = [
            'hour', 'day_of_week', 'day_of_month', 'month', 'quarter',
            'is_weekend', 'is_monday', 'is_friday',
            'is_morning_rush', 'is_evening_rush', 'is_lunch_rush', 'is_peak_hour', 'is_late_night',
            'is_business_hours', 'is_prime_time',
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'month_sin', 'month_cos'
        ]
        
        if self.verbose:
            print(f"    Created {len(temporal_features)} temporal features")
            print(f"    Peak hour trips: {df['is_peak_hour'].sum():,} ({df['is_peak_hour'].mean()*100:.1f}%)")
            print(f"    Weekend trips: {df['is_weekend'].sum():,} ({df['is_weekend'].mean()*100:.1f}%)")
        
        return df
    
    def create_trip_features(self, df):
        """
        Create trip characteristic features that capture distance, duration, and speed patterns.
        
        Args:
            df (pd.DataFrame): Input dataframe with trip metrics
            
        Returns:
            pd.DataFrame: Dataframe with added trip features
        """
        if self.verbose:
            print("\n Creating trip characteristic features...")
        
        df = df.copy()
        
        # Basic trip metrics
        df['trip_duration_minutes'] = df['Trip Seconds'] / 60
        df['trip_duration_hours'] = df['Trip Seconds'] / 3600
        df['trip_distance_km'] = df['Trip Miles'] * 1.60934
        
        # Speed calculations (with safety checks)
        df['speed_mph'] = np.where(
            df['Trip Seconds'] > 0,
            df['Trip Miles'] / (df['Trip Seconds'] / 3600),
            0
        )
        df['speed_kph'] = df['speed_mph'] * 1.60934
        
        # Efficiency metrics
        df['fare_per_mile'] = np.where(df['Trip Miles'] > 0, df['Fare'] / df['Trip Miles'], 0)
        df['fare_per_minute'] = np.where(df['trip_duration_minutes'] > 0, df['Fare'] / df['trip_duration_minutes'], 0)
        df['fare_per_hour'] = df['fare_per_minute'] * 60
        
        # Distance categories (based on strategic analysis)
        def categorize_distance(miles):
            if miles <= 1:
                return 'very_short'
            elif miles <= 2:
                return 'short'
            elif miles <= 5:
                return 'medium'
            elif miles <= 10:
                return 'long'
            elif miles <= 20:
                return 'very_long'
            else:
                return 'extreme'
        
        df['distance_category'] = df['Trip Miles'].apply(categorize_distance)
        
        # Duration categories
        def categorize_duration(minutes):
            if minutes <= 5:
                return 'very_short'
            elif minutes <= 10:
                return 'short'
            elif minutes <= 20:
                return 'medium'
            elif minutes <= 45:
                return 'long'
            elif minutes <= 90:
                return 'very_long'
            else:
                return 'extreme'
        
        df['duration_category'] = df['trip_duration_minutes'].apply(categorize_duration)
        
        # Speed categories
        def categorize_speed(mph):
            if mph <= 5:
                return 'very_slow'
            elif mph <= 15:
                return 'slow'
            elif mph <= 25:
                return 'moderate'
            elif mph <= 40:
                return 'fast'
            else:
                return 'very_fast'
        
        df['speed_category'] = df['speed_mph'].apply(categorize_speed)
        
        # Binary flags for extreme cases
        df['is_short_trip'] = (df['Trip Miles'] <= 2).astype(int)
        df['is_long_trip'] = (df['Trip Miles'] >= 10).astype(int)
        df['is_quick_trip'] = (df['trip_duration_minutes'] <= 10).astype(int)
        df['is_slow_trip'] = (df['speed_mph'] <= 10).astype(int)
        df['is_fast_trip'] = (df['speed_mph'] >= 30).astype(int)
        
        # Efficiency flags
        df['is_high_fare_per_mile'] = (df['fare_per_mile'] >= df['fare_per_mile'].quantile(0.9)).astype(int)
        df['is_high_fare_per_minute'] = (df['fare_per_minute'] >= df['fare_per_minute'].quantile(0.9)).astype(int)
        
        # Distance and duration bins for modeling
        df['distance_bin'] = pd.qcut(df['Trip Miles'], q=10, labels=False, duplicates='drop')
        df['duration_bin'] = pd.qcut(df['trip_duration_minutes'], q=10, labels=False, duplicates='drop')
        df['speed_bin'] = pd.qcut(df['speed_mph'], q=10, labels=False, duplicates='drop')
        
        trip_features = [
            'trip_duration_minutes', 'trip_duration_hours', 'trip_distance_km',
            'speed_mph', 'speed_kph', 'fare_per_mile', 'fare_per_minute', 'fare_per_hour',
            'is_short_trip', 'is_long_trip', 'is_quick_trip', 'is_slow_trip', 'is_fast_trip',
            'is_high_fare_per_mile', 'is_high_fare_per_minute',
            'distance_bin', 'duration_bin', 'speed_bin'
        ]
        
        if self.verbose:
            print(f"    Created {len(trip_features)} trip characteristic features")
            print(f"    Average speed: {df['speed_mph'].mean():.1f} mph")
            print(f"    Average fare per mile: ${df['fare_per_mile'].mean():.2f}")
            print(f"    Short trips (<= 2 miles): {df['is_short_trip'].sum():,} ({df['is_short_trip'].mean()*100:.1f}%)")
        
        return df
    
    def create_location_features(self, df):
        """
        Create location intelligence features based on pickup/dropoff areas.
        
        Args:
            df (pd.DataFrame): Input dataframe with location data
            
        Returns:
            pd.DataFrame: Dataframe with added location features
        """
        if self.verbose:
            print("\n Creating location intelligence features...")
        
        df = df.copy()
        
        # Handle missing community areas
        df['Pickup Community Area'] = df['Pickup Community Area'].fillna(-1)
        df['Dropoff Community Area'] = df['Dropoff Community Area'].fillna(-1)
        
        # Strategic areas based on our analysis
        high_demand_areas = [8, 76, 32, 28, 6]  # Top 5 pickup areas
        airport_areas = [76]  # O'Hare area
        downtown_areas = [8, 32, 28]  # Downtown core
        high_tip_areas = [76, 56, 5, 22, 24]  # Top tipping areas
        
        # Pickup location features
        df['pickup_is_high_demand'] = df['Pickup Community Area'].isin(high_demand_areas).astype(int)
        df['pickup_is_airport'] = df['Pickup Community Area'].isin(airport_areas).astype(int)
        df['pickup_is_downtown'] = df['Pickup Community Area'].isin(downtown_areas).astype(int)
        df['pickup_is_high_tip_area'] = df['Pickup Community Area'].isin(high_tip_areas).astype(int)
        
        # Dropoff location features
        df['dropoff_is_high_demand'] = df['Dropoff Community Area'].isin(high_demand_areas).astype(int)
        df['dropoff_is_airport'] = df['Dropoff Community Area'].isin(airport_areas).astype(int)
        df['dropoff_is_downtown'] = df['Dropoff Community Area'].isin(downtown_areas).astype(int)
        df['dropoff_is_high_tip_area'] = df['Dropoff Community Area'].isin(high_tip_areas).astype(int)
        
        # Trip patterns
        df['is_same_area'] = (df['Pickup Community Area'] == df['Dropoff Community Area']).astype(int)
        df['is_airport_pickup'] = df['pickup_is_airport']
        df['is_airport_dropoff'] = df['dropoff_is_airport']
        df['is_airport_trip'] = (df['is_airport_pickup'] | df['is_airport_dropoff']).astype(int)
        df['is_downtown_trip'] = (df['pickup_is_downtown'] | df['dropoff_is_downtown']).astype(int)
        
        # Create pickup-dropoff pair identifier (for high-frequency routes)
        df['route_pair'] = df['Pickup Community Area'].astype(str) + '_to_' + df['Dropoff Community Area'].astype(str)
        
        # Calculate area-based statistics for encoding
        pickup_stats = df.groupby('Pickup Community Area').agg({
            'Fare': ['mean', 'count'],
            'Tips': 'mean',
            'speed_mph': 'mean'
        }).reset_index()
        pickup_stats.columns = ['area', 'avg_fare_pickup', 'trip_count_pickup', 'avg_tip_pickup', 'avg_speed_pickup']
        
        dropoff_stats = df.groupby('Dropoff Community Area').agg({
            'Fare': ['mean', 'count'],
            'Tips': 'mean',
            'speed_mph': 'mean'
        }).reset_index()
        dropoff_stats.columns = ['area', 'avg_fare_dropoff', 'trip_count_dropoff', 'avg_tip_dropoff', 'avg_speed_dropoff']
        
        # Merge area statistics back to main dataframe
        df = df.merge(pickup_stats, left_on='Pickup Community Area', right_on='area', how='left', suffixes=('', '_pickup'))
        df = df.merge(dropoff_stats, left_on='Dropoff Community Area', right_on='area', how='left', suffixes=('', '_dropoff'))
        df = df.drop(['area', 'area_dropoff'], axis=1, errors='ignore')
        
        # Fill missing statistics with overall means
        numeric_columns = ['avg_fare_pickup', 'trip_count_pickup', 'avg_tip_pickup', 'avg_speed_pickup',
                          'avg_fare_dropoff', 'trip_count_dropoff', 'avg_tip_dropoff', 'avg_speed_dropoff']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].mean())
        
        location_features = [
            'pickup_is_high_demand', 'pickup_is_airport', 'pickup_is_downtown', 'pickup_is_high_tip_area',
            'dropoff_is_high_demand', 'dropoff_is_airport', 'dropoff_is_downtown', 'dropoff_is_high_tip_area',
            'is_same_area', 'is_airport_trip', 'is_downtown_trip',
            'avg_fare_pickup', 'trip_count_pickup', 'avg_tip_pickup', 'avg_speed_pickup',
            'avg_fare_dropoff', 'trip_count_dropoff', 'avg_tip_dropoff', 'avg_speed_dropoff'
        ]
        
        # Filter to only include columns that exist
        location_features = [col for col in location_features if col in df.columns]
        
        if self.verbose:
            print(f"    Created {len(location_features)} location intelligence features")
            print(f"    Airport trips: {df['is_airport_trip'].sum():,} ({df['is_airport_trip'].mean()*100:.1f}%)")
            print(f"    Downtown trips: {df['is_downtown_trip'].sum():,} ({df['is_downtown_trip'].mean()*100:.1f}%)")
            print(f"    High demand area trips: {df['pickup_is_high_demand'].sum():,} ({df['pickup_is_high_demand'].mean()*100:.1f}%)")
        
        return df
    
    def create_payment_features(self, df):
        """
        Create payment method features based on strategic analysis insights.
        
        Args:
            df (pd.DataFrame): Input dataframe with payment data
            
        Returns:
            pd.DataFrame: Dataframe with added payment features
        """
        if self.verbose:
            print("\n Creating payment method features...")
        
        df = df.copy()
        
        # Payment type flags (based on tip analysis)
        df['is_cash'] = (df['Payment Type'] == 'Cash').astype(int)
        df['is_credit_card'] = (df['Payment Type'] == 'Credit Card').astype(int)
        df['is_mobile'] = (df['Payment Type'] == 'Mobile').astype(int)
        df['is_digital_payment'] = (df['is_credit_card'] | df['is_mobile']).astype(int)
        
        # Expected tip based on payment method (from strategic analysis)
        payment_tip_mapping = {
            'Cash': 0.01,
            'Credit Card': 5.18,
            'Mobile': 3.20,
            'Prcard': 0.15,
            'Unknown': 0.00,
            'Dispute': 0.00,
            'No Charge': 0.41,
            'Prepaid': 0.00
        }
        
        df['expected_tip'] = df['Payment Type'].map(payment_tip_mapping).fillna(0)
        
        payment_features = [
            'is_cash', 'is_credit_card', 'is_mobile', 'is_digital_payment', 'expected_tip'
        ]
        
        if self.verbose:
            print(f"    Created {len(payment_features)} payment method features")
            print(f"    Digital payments: {df['is_digital_payment'].sum():,} ({df['is_digital_payment'].mean()*100:.1f}%)")
            print(f"    Cash payments: {df['is_cash'].sum():,} ({df['is_cash'].mean()*100:.1f}%)")
        
        return df
    
    def create_interaction_features(self, df):
        """
        Create interaction features that capture complex relationships.
        
        Args:
            df (pd.DataFrame): Input dataframe with base features
            
        Returns:
            pd.DataFrame: Dataframe with added interaction features
        """
        if self.verbose:
            print("\n Creating interaction features...")
        
        df = df.copy()
        
        # Time x Distance interactions
        df['peak_hour_distance'] = df['is_peak_hour'] * df['Trip Miles']
        df['weekend_distance'] = df['is_weekend'] * df['Trip Miles']
        df['rush_hour_long_trip'] = df['is_peak_hour'] * df['is_long_trip']
        
        # Time x Location interactions
        df['peak_hour_airport'] = df['is_peak_hour'] * df['is_airport_trip']
        df['weekend_downtown'] = df['is_weekend'] * df['is_downtown_trip']
        df['late_night_downtown'] = df['is_late_night'] * df['is_downtown_trip']
        
        # Distance x Speed interactions
        df['distance_speed_ratio'] = np.where(df['speed_mph'] > 0, df['Trip Miles'] / df['speed_mph'], 0)
        df['high_speed_long_trip'] = df['is_fast_trip'] * df['is_long_trip']
        df['slow_speed_short_trip'] = df['is_slow_trip'] * df['is_short_trip']
        
        # Payment x Location interactions
        df['digital_payment_airport'] = df['is_digital_payment'] * df['is_airport_trip']
        df['cash_payment_downtown'] = df['is_cash'] * df['is_downtown_trip']
        
        # Complex derived features
        df['efficiency_score'] = np.where(
            (df['trip_duration_minutes'] > 0) & (df['Trip Miles'] > 0),
            (df['Trip Miles'] / df['trip_duration_minutes']) * (df['Fare'] / df['Trip Miles']),
            0
        )
        
        # Time period x Trip characteristics
        df['morning_rush_short'] = df['is_morning_rush'] * df['is_short_trip']
        df['evening_rush_long'] = df['is_evening_rush'] * df['is_long_trip']
        df['weekend_high_fare'] = df['is_weekend'] * df['is_high_fare_per_mile']
        
        # Location x Trip characteristics
        df['airport_long_distance'] = df['is_airport_trip'] * df['is_long_trip']
        df['downtown_quick_trip'] = df['is_downtown_trip'] * df['is_quick_trip']
        
        interaction_features = [
            'peak_hour_distance', 'weekend_distance', 'rush_hour_long_trip',
            'peak_hour_airport', 'weekend_downtown', 'late_night_downtown',
            'distance_speed_ratio', 'high_speed_long_trip', 'slow_speed_short_trip',
            'digital_payment_airport', 'cash_payment_downtown', 'efficiency_score',
            'morning_rush_short', 'evening_rush_long', 'weekend_high_fare',
            'airport_long_distance', 'downtown_quick_trip'
        ]
        
        if self.verbose:
            print(f"    Created {len(interaction_features)} interaction features")
            print(f"    Peak hour airport trips: {df['peak_hour_airport'].sum():,}")
            print(f"    Weekend downtown trips: {df['weekend_downtown'].sum():,}")
        
        return df
    
    def encode_categorical_features(self, df):
        """
        Encode categorical features for machine learning.
        
        Args:
            df (pd.DataFrame): Input dataframe with categorical features
            
        Returns:
            pd.DataFrame: Dataframe with encoded categorical features
        """
        if self.verbose:
            print("\n Encoding categorical features...")
        
        df = df.copy()
        
        # One-hot encode categorical features
        categorical_features = ['time_period', 'distance_category', 'duration_category', 'speed_category']
        
        for feature in categorical_features:
            if feature in df.columns:
                dummies = pd.get_dummies(df[feature], prefix=feature, drop_first=True)
                df = pd.concat([df, dummies], axis=1)
                df = df.drop(feature, axis=1)
        
        # Label encode route pairs (for frequent routes only)
        if 'route_pair' in df.columns:
            route_counts = df['route_pair'].value_counts()
            frequent_routes = route_counts[route_counts >= 100].index  # Only routes with 100+ trips
            
            df['route_encoded'] = df['route_pair'].apply(
                lambda x: frequent_routes.get_loc(x) if x in frequent_routes else -1
            )
            df = df.drop('route_pair', axis=1)
        
        if self.verbose:
            print(f"    Encoded categorical features")
            print(f"    Final feature count: {len(df.columns)} columns")
        
        return df
    
    def select_features_for_modeling(self, df, target_column='Fare'):
        """
        Select and prepare features for machine learning models.
        
        Args:
            df (pd.DataFrame): Input dataframe with all features
            target_column (str): Name of the target variable
            
        Returns:
            tuple: (X, y, feature_names) for modeling
        """
        if self.verbose:
            print(f"\n Preparing features for modeling (target: {target_column})...")
        
        # Define columns to exclude from features
        exclude_columns = [
            # Target and related
            target_column, 'Tips', 'Tolls', 'Extras', 'Trip Total',
            # Raw identifiers
            'Trip ID', 'Taxi ID',
            # Raw timestamps (we have derived features)
            'Trip Start Timestamp', 'Trip End Timestamp', 'trip_start', 'trip_end',
            # Raw location names (we have encoded features)  
            'Pickup Centroid Location', 'Dropoff Centroid  Location',
            # Raw payment type (we have encoded features)
            'Payment Type',
            # Company info (too many categories)
            'Company',
            # Raw coordinates (may add distance features later)
            'Pickup Centroid Latitude', 'Pickup Centroid Longitude',
            'Dropoff Centroid Latitude', 'Dropoff Centroid Longitude',
            # Census tracts (too much missing data)
            'Pickup Census Tract', 'Dropoff Census Tract'
        ]
        
        # Get feature columns
        feature_columns = [col for col in df.columns if col not in exclude_columns]
        
        # Handle missing values in features
        X = df[feature_columns].copy()
        y = df[target_column].copy()
        
        # Fill missing values
        for col in X.columns:
            if X[col].dtype in ['float64', 'int64']:
                X[col] = X[col].fillna(X[col].median())
            else:
                X[col] = X[col].fillna(X[col].mode()[0] if not X[col].mode().empty else 'missing')
        
        # Convert boolean columns to int
        for col in X.columns:
            if X[col].dtype == 'bool':
                X[col] = X[col].astype(int)
        
        # Remove any remaining non-numeric columns
        numeric_columns = X.select_dtypes(include=[np.number]).columns
        X = X[numeric_columns]
        
        if self.verbose:
            print(f"    Selected {len(X.columns)} features for modeling")
            print(f"    Target variable stats:")
            print(f"      - Mean: ${y.mean():.2f}")
            print(f"      - Median: ${y.median():.2f}")
            print(f"      - Std: ${y.std():.2f}")
            print(f"      - Range: ${y.min():.2f} - ${y.max():.2f}")
        
        return X, y, list(X.columns)
    
    def create_feature_summary(self, X, feature_names):
        """
        Create a summary of engineered features.
        
        Args:
            X (pd.DataFrame): Feature matrix
            feature_names (list): List of feature names
            
        Returns:
            dict: Feature summary statistics
        """
        if self.verbose:
            print("\n Creating feature summary...")
        
        feature_summary = {
            'total_features': len(feature_names),
            'feature_types': {},
            'feature_stats': {}
        }
        
        # Categorize features by type
        feature_types = {
            'temporal': [f for f in feature_names if any(keyword in f.lower() for keyword in 
                        ['hour', 'day', 'weekend', 'rush', 'morning', 'evening', 'night', 'business', 'time', 'month', 'quarter'])],
            'trip_characteristics': [f for f in feature_names if any(keyword in f.lower() for keyword in 
                                   ['distance', 'duration', 'speed', 'trip', 'mile', 'minute', 'fare_per'])],
            'location': [f for f in feature_names if any(keyword in f.lower() for keyword in 
                        ['pickup', 'dropoff', 'airport', 'downtown', 'area', 'community', 'avg_'])],
            'payment': [f for f in feature_names if any(keyword in f.lower() for keyword in 
                       ['cash', 'credit', 'mobile', 'digital', 'payment', 'tip'])],
            'interaction': [f for f in feature_names if '_' in f and any(keyword in f.lower() for keyword in 
                           ['peak_hour', 'weekend_', 'rush_', 'digital_payment', 'efficiency'])],
            'encoded': [f for f in feature_names if any(keyword in f.lower() for keyword in 
                       ['_bin', '_encoded', 'time_period_', 'distance_category_', 'duration_category_', 'speed_category_'])]
        }
        
        # Count features by type
        for feat_type, feats in feature_types.items():
            feature_summary['feature_types'][feat_type] = len(feats)
        
        # Calculate basic statistics
        feature_summary['feature_stats'] = {
            'mean_values': X.mean().to_dict(),
            'std_values': X.std().to_dict(),
            'missing_counts': X.isnull().sum().to_dict(),
            'zero_counts': (X == 0).sum().to_dict()
        }
        
        if self.verbose:
            print(f"    Feature type breakdown:")
            for feat_type, count in feature_summary['feature_types'].items():
                print(f"      - {feat_type.title()}: {count} features")
        
        return feature_summary
    
    def save_features(self, X, y, feature_names, file_prefix="engineered_features"):
        """
        Save engineered features and metadata.
        
        Args:
            X (pd.DataFrame): Feature matrix
            y (pd.Series): Target variable
            feature_names (list): List of feature names
            file_prefix (str): Prefix for output files
        """
        if self.verbose:
            print(f"\n Saving engineered features...")
        
        # Ensure reports directory exists
        os.makedirs('reports/chapter3', exist_ok=True)
        
        # Save features as CSV
        feature_df = X.copy()
        feature_df['target'] = y
        feature_df.to_csv(f'reports/chapter3/{file_prefix}.csv', index=False)
        
        # Save feature metadata
        feature_summary = self.create_feature_summary(X, feature_names)
        
        metadata = {
            'timestamp': datetime.now().isoformat(),
            'total_samples': len(X),
            'total_features': len(feature_names),
            'feature_names': feature_names,
            'feature_summary': feature_summary,
            'target_stats': {
                'mean': float(y.mean()),
                'median': float(y.median()),
                'std': float(y.std()),
                'min': float(y.min()),
                'max': float(y.max())
            }
        }
        
        with open(f'reports/chapter3/{file_prefix}_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        if self.verbose:
            print(f"    Saved features to: reports/chapter3/{file_prefix}.csv")
            print(f"    Saved metadata to: reports/chapter3/{file_prefix}_metadata.json")
            print(f"    Dataset shape: {X.shape}")
    
    def create_feature_importance_plot(self, X, y, feature_names, max_features=20):
        """
        Create a feature importance visualization using correlation with target.
        
        Args:
            X (pd.DataFrame): Feature matrix
            y (pd.Series): Target variable
            feature_names (list): List of feature names
            max_features (int): Maximum number of features to show
        """
        if self.verbose:
            print(f"\n Creating feature importance visualization...")
        
        # Calculate correlation with target
        correlations = X.corrwith(y).abs().sort_values(ascending=False)
        top_features = correlations.head(max_features)
        
        # Create visualization
        plt.figure(figsize=(12, 8))
        
        # Horizontal bar plot
        colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
        bars = plt.barh(range(len(top_features)), top_features.values, color=colors)
        
        plt.yticks(range(len(top_features)), top_features.index)
        plt.xlabel('Absolute Correlation with Fare')
        plt.title(f'Top {max_features} Features by Correlation with Target Variable')
        plt.gca().invert_yaxis()
        
        # Add value labels
        for i, (bar, value) in enumerate(zip(bars, top_features.values)):
            plt.text(value + 0.001, bar.get_y() + bar.get_height()/2, 
                    f'{value:.3f}', va='center', fontsize=8)
        
        plt.tight_layout()
        plt.savefig('reports/chapter3/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        if self.verbose:
            print(f"    Saved feature importance plot to: reports/chapter3/feature_importance.png")
            print(f"    Top 5 features:")
            for i, (feature, corr) in enumerate(top_features.head().items(), 1):
                print(f"      {i}. {feature}: {corr:.3f}")
    
    def run_complete_pipeline(self, file_path="chicago_taxi_2021_complete.csv", file_prefix="engineered_features_2021"):
        """
        Run the complete feature engineering pipeline.
        
        Args:
            file_path (str): Path to the input CSV file
            file_prefix (str): Prefix for output files
            
        Returns:
            tuple: (X, y, feature_names) ready for modeling
        """
        print(f" Starting feature engineering pipeline for: {file_path}")
        print("=" * 60)
        
        # Step 1: Load data
        df = self.load_data(file_path)
        if df is None:
            return None, None, None
        
        # Step 2: Create all features
        df = self.create_temporal_features(df)
        df = self.create_trip_features(df)
        df = self.create_location_features(df)
        df = self.create_payment_features(df)
        df = self.create_interaction_features(df)
        df = self.encode_categorical_features(df)
        
        # Step 3: Prepare for modeling
        X, y, feature_names = self.select_features_for_modeling(df)
        
        # Step 4: Save results
        self.save_features(X, y, feature_names, file_prefix=file_prefix)
        
        # Step 5: Create visualizations (only for training data to avoid duplication)
        if "2021" in file_prefix:
            self.create_feature_importance_plot(X, y, feature_names)
        
        print(f"\n FEATURE ENGINEERING COMPLETED FOR {file_path}!")
        print("=" * 60)
        
        return X, y, feature_names

def main():
    """
    Main function to run feature engineering for both 2021 and 2024 datasets.
    """
    # Initialize feature engineer
    engineer = FeatureEngineer(verbose=True)
    
    print("=" * 80)
    print(" MISSION 3.1: FEATURE ENGINEERING FOR CHICAGO TAXI DATA")
    print("=" * 80)
    print("Processing both 2021 (training) and 2024 (validation) datasets...\n")
    
    # Process 2021 data (for model training)
    print("\n" + "" * 40)
    print("STEP 1: Processing 2021 Data (Training Set)")
    print("" * 40)
    X_2021, y_2021, feature_names_2021 = engineer.run_complete_pipeline(
        file_path="chicago_taxi_2021_complete.csv",
        file_prefix="engineered_features_2021"
    )
    
    if X_2021 is not None:
        print(f"\n 2021 Data Processing Complete:")
        print(f"   - Features shape: {X_2021.shape}")
        print(f"   - Target shape: {y_2021.shape}")
        print(f"   - Saved to: reports/chapter3/engineered_features_2021.csv")
    
    # Process 2024 data (for time travel validation)
    print("\n" + "" * 40)
    print("STEP 2: Processing 2024 Data (Validation Set - Time Travel Test)")
    print("" * 40)
    X_2024, y_2024, feature_names_2024 = engineer.run_complete_pipeline(
        file_path="chicago_taxi_2024_complete.csv",
        file_prefix="engineered_features_2024"
    )
    
    if X_2024 is not None:
        print(f"\n 2024 Data Processing Complete:")
        print(f"   - Features shape: {X_2024.shape}")
        print(f"   - Target shape: {y_2024.shape}")
        print(f"   - Saved to: reports/chapter3/engineered_features_2024.csv")
    
    # Final summary
    print("\n" + "=" * 80)
    print(" FEATURE ENGINEERING PIPELINE COMPLETED!")
    print("=" * 80)
    print("\n Generated Files:")
    print("   Training Data (2021):")
    print("      - reports/chapter3/engineered_features_2021.csv")
    print("      - reports/chapter3/engineered_features_2021_metadata.json")
    print("      - reports/chapter3/feature_importance.png")
    print("\n   Validation Data (2024):")
    print("      - reports/chapter3/engineered_features_2024.csv")
    print("      - reports/chapter3/engineered_features_2024_metadata.json")
    print("\n Ready for Mission 3.2: Model Training!")
    print("   Use 2021 data for training and 2024 data for time travel validation")
    
    # Show comparison
    if X_2021 is not None and X_2024 is not None:
        print(f"\n Dataset Comparison:")
        print(f"   2021: {X_2021.shape[0]:,} samples x {X_2021.shape[1]} features")
        print(f"   2024: {X_2024.shape[0]:,} samples x {X_2024.shape[1]} features")
        print(f"   Feature count match: {' Yes' if X_2021.shape[1] == X_2024.shape[1] else ' No'}")

if __name__ == "__main__":
    main() 