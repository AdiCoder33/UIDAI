"""
Data loading utilities with caching for UIDAI Dashboard
"""

import pandas as pd
import streamlit as st
import os
from typing import Tuple
from .constants import ANOMALY_RESULTS_FILE, FEATURES_FILE, WATCHLIST_FILE


@st.cache_data(ttl=3600)  # Cache for 1 hour
def load_all_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load all three CSV files with caching.
    
    Returns:
        Tuple of (anomaly_df, features_df, watchlist_df)
    """
    try:
        # Load anomaly results
        anomaly_df = pd.read_csv(ANOMALY_RESULTS_FILE)
        
        # Load features
        features_df = pd.read_csv(FEATURES_FILE)
        
        # Load watchlist
        watchlist_df = pd.read_csv(WATCHLIST_FILE)
        
        # Basic data cleaning
        anomaly_df = clean_data(anomaly_df)
        features_df = clean_data(features_df)
        watchlist_df = clean_data(watchlist_df)
        
        return anomaly_df, features_df, watchlist_df
        
    except FileNotFoundError as e:
        st.error(f"Data file not found: {e}")
        st.stop()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean common data quality issues.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Cleaned DataFrame
    """
    df = df.copy()
    
    # Handle infinite values
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    for col in numeric_cols:
        df[col] = df[col].replace([float('inf'), float('-inf')], pd.NA)
    
    # Ensure proper data types
    if 'month' in df.columns:
        df['month'] = df['month'].astype(str)
    
    if 'state' in df.columns:
        df['state'] = df['state'].astype(str).str.strip()
    
    if 'district' in df.columns:
        df['district'] = df['district'].astype(str).str.strip()
    
    if 'pincode' in df.columns:
        df['pincode'] = df['pincode'].astype(str)
    
    return df


@st.cache_data
def merge_anomaly_features() -> pd.DataFrame:
    """
    Merge anomaly results with features for detailed analysis.
    
    Returns:
        Merged DataFrame
    """
    anomaly_df, features_df, _ = load_all_data()
    
    merged_df = pd.merge(
        anomaly_df,
        features_df,
        on=['month', 'state', 'district', 'pincode'],
        how='inner',
        suffixes=('_anomaly', '_features')
    )
    
    return merged_df


def filter_unknown_codes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter out unknown/test data codes (100000).
    
    Args:
        df: Input DataFrame
        
    Returns:
        Filtered DataFrame
    """
    df_filtered = df.copy()
    
    if 'state' in df_filtered.columns:
        df_filtered = df_filtered[df_filtered['state'] != '100000']
    
    if 'district' in df_filtered.columns:
        df_filtered = df_filtered[df_filtered['district'] != '100000']
    
    if 'pincode' in df_filtered.columns:
        df_filtered = df_filtered[df_filtered['pincode'] != '100000']
    
    return df_filtered


def get_latest_month(df: pd.DataFrame) -> str:
    """
    Get the latest month from the dataset.
    
    Args:
        df: DataFrame with 'month' column
        
    Returns:
        Latest month as string
    """
    if 'month' in df.columns:
        return df['month'].max()
    return None


def categorize_risk(score: float) -> str:
    """
    Categorize risk based on anomaly score.
    
    Args:
        score: Final anomaly score
        
    Returns:
        Risk category string
    """
    from .constants import LOW_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD
    
    if pd.isna(score):
        return 'Unknown'
    elif score < LOW_RISK_THRESHOLD:
        return 'Low Risk'
    elif score < MEDIUM_RISK_THRESHOLD:
        return 'Medium Risk'
    else:
        return 'High Risk'


def get_data_freshness() -> dict:
    """
    Get metadata about data freshness and coverage.
    
    Returns:
        Dictionary with data statistics
    """
    anomaly_df, features_df, watchlist_df = load_all_data()
    
    return {
        'total_records': len(anomaly_df),
        'watchlist_count': len(watchlist_df),
        'months_covered': anomaly_df['month'].nunique() if 'month' in anomaly_df.columns else 0,
        'states_covered': anomaly_df['state'].nunique() if 'state' in anomaly_df.columns else 0,
        'latest_month': get_latest_month(anomaly_df)
    }
