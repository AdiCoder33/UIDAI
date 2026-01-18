"""
UIDAI Aadhaar Phase 2: OTP Health & Age-Transition Risk Feature Engineering

This script engineers robust, explainable features to quantify:
- OTP Reachability Decay
- Age-Transition Biometric Delay

Author: Data Science Team
Date: January 2026
"""

import pandas as pd
import numpy as np
import warnings
from typing import Tuple, Dict

warnings.filterwarnings('ignore')

# Configuration
INPUT_FILE = "Data/master_table_phase1.csv"
OUTPUT_FILE = "Data/features_phase2.csv"

# Weights for composite risk scores
OHRS_WEIGHTS = {
    'mobile_update_rate_adult': 0.4,
    'mobile_update_volatility_3m': 0.3,
    'mobile_update_spike_ratio': 0.3
}

ATGI_WEIGHTS = {
    'age_transition_gap': 0.6,
    'age_transition_delay_ratio_inv': 0.4
}


def print_section_header(title: str) -> None:
    """Print formatted section header."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def safe_divide(numerator: pd.Series, denominator: pd.Series, 
                fill_value: float = 0.0) -> pd.Series:
    """
    Safely divide two series, handling division by zero.
    
    Args:
        numerator: Numerator series
        denominator: Denominator series
        fill_value: Value to use when denominator is 0
        
    Returns:
        Result series with safe division
    """
    result = numerator / denominator.replace(0, np.nan)
    return result.fillna(fill_value)


def winsorize(series: pd.Series, lower_percentile: float = 0.01, 
              upper_percentile: float = 0.99) -> pd.Series:
    """
    Cap extreme outliers using winsorization.
    
    Args:
        series: Series to winsorize
        lower_percentile: Lower percentile threshold
        upper_percentile: Upper percentile threshold
        
    Returns:
        Winsorized series
    """
    lower_bound = series.quantile(lower_percentile)
    upper_bound = series.quantile(upper_percentile)
    return series.clip(lower=lower_bound, upper=upper_bound)


def normalize_to_01(series: pd.Series) -> pd.Series:
    """
    Normalize series to [0, 1] range.
    
    Args:
        series: Series to normalize
        
    Returns:
        Normalized series
    """
    min_val = series.min()
    max_val = series.max()
    
    if max_val == min_val:
        return pd.Series(0.5, index=series.index)
    
    return (series - min_val) / (max_val - min_val)


def load_and_validate_data(file_path: str) -> pd.DataFrame:
    """
    Load and validate Phase 1 master dataset.
    
    Args:
        file_path: Path to master_table_phase1.csv
        
    Returns:
        Validated DataFrame
    """
    print_section_header("TASK 1: Load & Validate Input")
    
    print(f"\n📁 Loading data from: {file_path}")
    df = pd.read_csv(file_path)
    
    print(f"   ✅ Loaded {len(df):,} rows × {len(df.columns)} columns")
    
    # Sort by pincode and month
    print(f"\n📊 Sorting by (pincode, month)...")
    df = df.sort_values(['pincode', 'month']).reset_index(drop=True)
    print(f"   ✅ Data sorted")
    
    # Check for duplicates
    print(f"\n🔍 Checking for duplicate (month, pincode) rows...")
    duplicates = df.duplicated(subset=['month', 'pincode']).sum()
    if duplicates > 0:
        print(f"   ⚠️  Warning: {duplicates} duplicate (month, pincode) rows found!")
        df = df.drop_duplicates(subset=['month', 'pincode'], keep='first')
        print(f"   ✅ Duplicates removed, keeping first occurrence")
    else:
        print(f"   ✅ No duplicates found")
    
    # Print basic statistics
    print(f"\n📊 Dataset Statistics:")
    print(f"   Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"   Time range: {df['month'].min()} to {df['month'].max()}")
    print(f"   Months covered: {df['month'].nunique()}")
    print(f"   Unique pincodes: {df['pincode'].nunique():,}")
    print(f"\n   Column list:")
    for col in df.columns:
        print(f"      - {col}")
    
    return df


def create_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create base normalization features.
    
    Features:
    - total_enroll: Total enrollment count
    - adult_share: Proportion of adults in enrollment
    - mobile_update_rate_adult: Mobile updates per adult enrolled
    - mobile_update_rate_child: Mobile updates per child enrolled
    - biometric_update_rate_adult: Biometric updates per adult enrolled
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with base features added
    """
    print_section_header("TASK 2: Base Normalisation Features")
    
    df_features = df.copy()
    
    # Population baselines
    print(f"\n📊 Creating population baseline features...")
    df_features['total_enroll'] = (
        df_features['enroll_0_5'] + 
        df_features['enroll_5_17'] + 
        df_features['enroll_18_plus']
    )
    
    df_features['adult_share'] = safe_divide(
        df_features['enroll_18_plus'],
        df_features['total_enroll'],
        fill_value=0.0
    )
    
    print(f"   ✅ Created: total_enroll, adult_share")
    
    # Update intensity ratios
    print(f"\n📊 Creating update intensity ratio features...")
    
    df_features['mobile_update_rate_adult'] = safe_divide(
        df_features['demo_mobile_18_plus'],
        df_features['enroll_18_plus'],
        fill_value=0.0
    )
    
    df_features['mobile_update_rate_child'] = safe_divide(
        df_features['demo_mobile_5_17'],
        df_features['enroll_5_17'],
        fill_value=0.0
    )
    
    df_features['biometric_update_rate_adult'] = safe_divide(
        df_features['bio_18_plus'],
        df_features['enroll_18_plus'],
        fill_value=0.0
    )
    
    print(f"   ✅ Created: mobile_update_rate_adult, mobile_update_rate_child")
    print(f"   ✅ Created: biometric_update_rate_adult")
    
    # Print summary statistics
    print(f"\n📊 Base Feature Statistics:")
    base_cols = ['total_enroll', 'adult_share', 'mobile_update_rate_adult',
                 'mobile_update_rate_child', 'biometric_update_rate_adult']
    print(df_features[base_cols].describe().to_string())
    
    return df_features


def create_otp_decay_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create OTP reachability decay features using time-series analysis.
    
    Features:
    - mobile_update_volatility_3m: 3-month rolling std of mobile update rate
    - mobile_update_spike_ratio: Current value vs 6-month rolling mean
    - mobile_update_growth: Month-over-month percent change
    
    Args:
        df: Input DataFrame with base features
        
    Returns:
        DataFrame with OTP decay features added
    """
    print_section_header("TASK 3: OTP Reachability Decay Features")
    
    df_features = df.copy()
    
    print(f"\n📊 Creating time-dependent OTP decay features (per pincode)...")
    
    # Group by pincode for time-series operations
    grouped = df_features.groupby('pincode')
    
    # 1. Mobile update volatility (3-month rolling std)
    print(f"\n   Computing 3-month rolling volatility...")
    df_features['mobile_update_volatility_3m'] = grouped['mobile_update_rate_adult'].transform(
        lambda x: x.rolling(window=3, min_periods=1).std().fillna(0)
    )
    
    # 2. Mobile update spike ratio (current / 6-month rolling mean)
    print(f"   Computing spike ratio (current vs 6-month mean)...")
    rolling_mean_6m = grouped['mobile_update_rate_adult'].transform(
        lambda x: x.rolling(window=6, min_periods=1).mean()
    )
    df_features['mobile_update_spike_ratio'] = safe_divide(
        df_features['mobile_update_rate_adult'],
        rolling_mean_6m,
        fill_value=1.0
    )
    
    # 3. Mobile update growth (month-over-month percent change)
    print(f"   Computing month-over-month growth rate...")
    df_features['mobile_update_growth'] = grouped['mobile_update_rate_adult'].transform(
        lambda x: x.pct_change().fillna(0)
    )
    
    # Cap extreme values
    print(f"\n   Applying winsorization to cap extreme outliers...")
    df_features['mobile_update_volatility_3m'] = winsorize(
        df_features['mobile_update_volatility_3m']
    )
    df_features['mobile_update_spike_ratio'] = winsorize(
        df_features['mobile_update_spike_ratio']
    )
    df_features['mobile_update_growth'] = winsorize(
        df_features['mobile_update_growth']
    )
    
    print(f"\n   ✅ Created: mobile_update_volatility_3m")
    print(f"   ✅ Created: mobile_update_spike_ratio")
    print(f"   ✅ Created: mobile_update_growth")
    
    # Interpretation guide
    print(f"\n💡 Interpretation:")
    print(f"   - Higher volatility → Unstable mobile update patterns → Higher OTP risk")
    print(f"   - Spike ratio > 1 → Sudden increase (anomaly detection signal)")
    print(f"   - Negative growth → Declining mobile updates → Higher OTP decay risk")
    
    # Statistics
    print(f"\n📊 OTP Decay Feature Statistics:")
    otp_cols = ['mobile_update_volatility_3m', 'mobile_update_spike_ratio', 
                'mobile_update_growth']
    print(df_features[otp_cols].describe().to_string())
    
    return df_features


def create_age_transition_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create age-transition biometric delay features.
    
    Note: Since we only have 9 months of data (March-December 2025), 
    60-month lag is not available. We use a 6-month lag as a proxy 
    for demonstration purposes.
    
    Features:
    - expected_bio_5_17: Expected biometric updates based on lagged enrollment
    - age_transition_gap: Difference between expected and actual biometric updates
    - age_transition_delay_ratio: Ratio of actual to expected biometric updates
    
    Args:
        df: Input DataFrame with base features
        
    Returns:
        DataFrame with age-transition features added
    """
    print_section_header("TASK 4: Age-Transition Biometric Delay Features")
    
    df_features = df.copy()
    
    print(f"\n⚠️  Data Availability Note:")
    print(f"   Ideal lag for age transition (0-5 → 5-17): 60 months")
    print(f"   Available data: {df['month'].nunique()} months (Mar-Dec 2025)")
    print(f"   Fallback: Using 6-month lag as proxy for demonstration")
    
    print(f"\n📊 Creating age-transition features (per pincode)...")
    
    # Group by pincode
    grouped = df_features.groupby('pincode')
    
    # Expected bio_5_17 based on lagged enroll_0_5 (using 6-month lag)
    print(f"\n   Computing expected biometric updates from lagged enrollment...")
    df_features['expected_bio_5_17'] = grouped['enroll_0_5'].shift(6).fillna(0)
    
    # Age transition gap (expected - actual)
    print(f"   Computing age transition gap...")
    df_features['age_transition_gap'] = (
        df_features['expected_bio_5_17'] - df_features['bio_5_17']
    )
    
    # Age transition delay ratio (actual / expected)
    print(f"   Computing age transition delay ratio...")
    df_features['age_transition_delay_ratio'] = safe_divide(
        df_features['bio_5_17'],
        df_features['expected_bio_5_17'],
        fill_value=1.0
    )
    
    # Cap extreme values
    print(f"\n   Applying winsorization to cap extreme outliers...")
    df_features['age_transition_gap'] = winsorize(
        df_features['age_transition_gap']
    )
    df_features['age_transition_delay_ratio'] = winsorize(
        df_features['age_transition_delay_ratio']
    )
    
    print(f"\n   ✅ Created: expected_bio_5_17")
    print(f"   ✅ Created: age_transition_gap")
    print(f"   ✅ Created: age_transition_delay_ratio")
    
    # Interpretation guide
    print(f"\n💡 Interpretation:")
    print(f"   - Positive gap → Fewer biometric updates than expected → Delay risk")
    print(f"   - Delay ratio < 1 → Under-performance in biometric updates")
    print(f"   - Delay ratio > 1 → Over-performance (catch-up or data quality issue)")
    
    # Statistics
    print(f"\n📊 Age-Transition Feature Statistics:")
    age_cols = ['expected_bio_5_17', 'age_transition_gap', 
                'age_transition_delay_ratio']
    print(df_features[age_cols].describe().to_string())
    
    return df_features


def create_composite_risk_indices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build composite risk indicators:
    - OTP Health Risk Score (OHRS)
    - Age-Transition Gap Index (ATGI)
    
    Args:
        df: Input DataFrame with all features
        
    Returns:
        DataFrame with composite risk indices added
    """
    print_section_header("TASK 5: Composite Risk Indicators")
    
    df_features = df.copy()
    
    # OTP Health Risk Score (OHRS)
    print(f"\n📊 Building OTP Health Risk Score (OHRS)...")
    print(f"   Component weights:")
    for feature, weight in OHRS_WEIGHTS.items():
        print(f"      - {feature:35s}: {weight:.1%}")
    
    # Normalize components to [0,1]
    ohrs_components = {}
    for feature in OHRS_WEIGHTS.keys():
        normalized = normalize_to_01(df_features[feature])
        ohrs_components[feature] = normalized
    
    # Weighted sum
    ohrs_raw = sum(
        ohrs_components[feat] * weight 
        for feat, weight in OHRS_WEIGHTS.items()
    )
    
    # Normalize final score to [0,1]
    df_features['OHRS'] = normalize_to_01(ohrs_raw)
    
    print(f"   ✅ Created: OHRS (normalized to [0,1])")
    
    # Age-Transition Gap Index (ATGI)
    print(f"\n📊 Building Age-Transition Gap Index (ATGI)...")
    
    # Create inverse of delay ratio (so lower ratio = higher risk)
    df_features['age_transition_delay_ratio_inv'] = (
        1 - df_features['age_transition_delay_ratio']
    ).clip(lower=0)
    
    print(f"   Component weights:")
    for feature, weight in ATGI_WEIGHTS.items():
        print(f"      - {feature:35s}: {weight:.1%}")
    
    # Normalize components to [0,1]
    atgi_components = {}
    atgi_components['age_transition_gap'] = normalize_to_01(
        df_features['age_transition_gap']
    )
    atgi_components['age_transition_delay_ratio_inv'] = normalize_to_01(
        df_features['age_transition_delay_ratio_inv']
    )
    
    # Weighted sum
    atgi_raw = sum(
        atgi_components[feat] * weight 
        for feat, weight in ATGI_WEIGHTS.items()
    )
    
    # Normalize final score to [0,1]
    df_features['ATGI'] = normalize_to_01(atgi_raw)
    
    print(f"   ✅ Created: ATGI (normalized to [0,1])")
    
    # Interpretation guide
    print(f"\n💡 Risk Score Interpretation:")
    print(f"   OHRS (OTP Health Risk Score):")
    print(f"      0.0 → Low risk   (stable mobile updates)")
    print(f"      1.0 → High risk  (volatile, declining, or spiking mobile updates)")
    print(f"\n   ATGI (Age-Transition Gap Index):")
    print(f"      0.0 → Low risk   (biometric updates match expected transitions)")
    print(f"      1.0 → High risk  (significant gap in age-transition biometric updates)")
    
    # Statistics
    print(f"\n📊 Composite Risk Index Statistics:")
    risk_cols = ['OHRS', 'ATGI']
    print(df_features[risk_cols].describe().to_string())
    
    # Risk distribution
    print(f"\n📊 Risk Distribution:")
    for col in risk_cols:
        high_risk = (df_features[col] > 0.7).sum()
        medium_risk = ((df_features[col] > 0.3) & (df_features[col] <= 0.7)).sum()
        low_risk = (df_features[col] <= 0.3).sum()
        
        print(f"\n   {col}:")
        print(f"      High risk (> 0.7):    {high_risk:,} ({high_risk/len(df_features)*100:.1f}%)")
        print(f"      Medium risk (0.3-0.7): {medium_risk:,} ({medium_risk/len(df_features)*100:.1f}%)")
        print(f"      Low risk (≤ 0.3):      {low_risk:,} ({low_risk/len(df_features)*100:.1f}%)")
    
    return df_features


def perform_feature_hygiene(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean up features for ML readiness.
    
    Operations:
    - Handle missing values with logical defaults
    - Drop intermediate helper columns
    - Ensure all features are numeric
    - Final outlier capping
    
    Args:
        df: Input DataFrame with all features
        
    Returns:
        Clean ML-ready DataFrame
    """
    print_section_header("TASK 6: Feature Hygiene")
    
    df_clean = df.copy()
    
    # Handle missing values
    print(f"\n🧹 Handling missing values...")
    missing_before = df_clean.isnull().sum().sum()
    df_clean = df_clean.fillna(0)
    missing_after = df_clean.isnull().sum().sum()
    print(f"   Missing values before: {missing_before:,}")
    print(f"   Missing values after:  {missing_after:,}")
    print(f"   ✅ All missing values filled with logical defaults")
    
    # Drop intermediate helper columns
    print(f"\n🗑️  Dropping intermediate helper columns...")
    helper_cols = ['age_transition_delay_ratio_inv']
    existing_helpers = [col for col in helper_cols if col in df_clean.columns]
    
    if existing_helpers:
        df_clean = df_clean.drop(columns=existing_helpers)
        print(f"   Dropped: {', '.join(existing_helpers)}")
    else:
        print(f"   No helper columns to drop")
    
    # Ensure all numeric
    print(f"\n🔢 Verifying data types...")
    non_numeric_cols = []
    for col in df_clean.columns:
        if col not in ['month', 'state', 'district', 'pincode']:
            if not pd.api.types.is_numeric_dtype(df_clean[col]):
                non_numeric_cols.append(col)
    
    if non_numeric_cols:
        print(f"   ⚠️  Non-numeric feature columns found: {non_numeric_cols}")
        for col in non_numeric_cols:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce').fillna(0)
        print(f"   ✅ Converted to numeric")
    else:
        print(f"   ✅ All feature columns are numeric")
    
    # Final check
    print(f"\n✅ Feature hygiene complete")
    print(f"   Final shape: {df_clean.shape[0]:,} rows × {df_clean.shape[1]} columns")
    
    return df_clean


def save_and_analyze_output(df: pd.DataFrame, output_path: str) -> None:
    """
    Save final feature table and perform analysis.
    
    Args:
        df: Final feature DataFrame
        output_path: Path to output CSV file
    """
    print_section_header("TASK 7: Output & Analysis")
    
    # Save to CSV
    print(f"\n💾 Saving feature table to: {output_path}")
    df.to_csv(output_path, index=False)
    
    import os
    file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
    print(f"   ✅ File saved successfully ({file_size:.2f} MB)")
    
    # Preview
    print(f"\n👀 Preview - First 10 rows:")
    preview_cols = ['month', 'pincode', 'total_enroll', 'adult_share',
                   'mobile_update_rate_adult', 'mobile_update_volatility_3m',
                   'age_transition_gap', 'OHRS', 'ATGI']
    
    display_cols = [col for col in preview_cols if col in df.columns]
    print(df[display_cols].head(10).to_string())
    
    # Correlation matrix
    print(f"\n📊 Correlation Matrix - Major Features:")
    
    correlation_features = [
        'mobile_update_rate_adult',
        'mobile_update_volatility_3m',
        'mobile_update_spike_ratio',
        'biometric_update_rate_adult',
        'age_transition_gap',
        'age_transition_delay_ratio',
        'OHRS',
        'ATGI'
    ]
    
    existing_corr_features = [col for col in correlation_features if col in df.columns]
    corr_matrix = df[existing_corr_features].corr()
    print(corr_matrix.to_string())
    
    # Feature explanations
    print(f"\n" + "=" * 80)
    print(f"  📝 FEATURE EXPLANATIONS")
    print(f"=" * 80)
    
    explanations = {
        'total_enroll': {
            'description': 'Total enrollment count (all age groups)',
            'supports': 'Population baseline for normalization'
        },
        'adult_share': {
            'description': 'Proportion of adults (18+) in total enrollment',
            'supports': 'Demographic composition indicator'
        },
        'mobile_update_rate_adult': {
            'description': 'Mobile updates per adult enrolled',
            'supports': 'OTP decay - Core metric for mobile reachability'
        },
        'mobile_update_rate_child': {
            'description': 'Mobile updates per child enrolled (5-17)',
            'supports': 'OTP decay - Child demographic mobile reach'
        },
        'biometric_update_rate_adult': {
            'description': 'Biometric updates per adult enrolled',
            'supports': 'System engagement and compliance tracking'
        },
        'mobile_update_volatility_3m': {
            'description': '3-month rolling std of mobile update rate',
            'supports': 'OTP decay - Instability in mobile update patterns'
        },
        'mobile_update_spike_ratio': {
            'description': 'Current mobile rate vs 6-month average',
            'supports': 'OTP decay - Anomaly detection (sudden changes)'
        },
        'mobile_update_growth': {
            'description': 'Month-over-month % change in mobile updates',
            'supports': 'OTP decay - Trend direction (growth vs decline)'
        },
        'expected_bio_5_17': {
            'description': 'Expected bio updates based on lagged enrollment',
            'supports': 'Age-transition - Baseline expectation'
        },
        'age_transition_gap': {
            'description': 'Expected minus actual biometric updates (5-17)',
            'supports': 'Age-transition - Measures delay magnitude'
        },
        'age_transition_delay_ratio': {
            'description': 'Actual bio updates / Expected bio updates',
            'supports': 'Age-transition - Performance vs expectation'
        },
        'OHRS': {
            'description': 'OTP Health Risk Score [0,1]',
            'supports': 'OTP decay - Composite indicator of mobile update risk'
        },
        'ATGI': {
            'description': 'Age-Transition Gap Index [0,1]',
            'supports': 'Age-transition - Composite indicator of biometric delay'
        }
    }
    
    for feature, info in explanations.items():
        if feature in df.columns:
            print(f"\n   {feature}:")
            print(f"      Description: {info['description']}")
            print(f"      Supports:    {info['supports']}")
    
    # Final summary
    print(f"\n" + "=" * 80)
    print(f"  ✅ PHASE 2 COMPLETE")
    print(f"=" * 80)
    print(f"\n   ML-Ready Features: {len([col for col in df.columns if col not in ['month', 'state', 'district', 'pincode']])}")
    print(f"   Total Rows: {len(df):,}")
    print(f"   Ready for Phase 3: Anomaly Detection & Early-Warning Modeling")
    print(f"\n" + "=" * 80)


def main():
    """Main execution pipeline for Phase 2."""
    
    print("=" * 80)
    print("  PHASE 2: OTP HEALTH & AGE-TRANSITION RISK FEATURE ENGINEERING")
    print("=" * 80)
    
    from datetime import datetime
    print(f"\nExecution started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Task 1: Load & Validate
        df = load_and_validate_data(INPUT_FILE)
        
        # Task 2: Base Features
        df = create_base_features(df)
        
        # Task 3: OTP Decay Features
        df = create_otp_decay_features(df)
        
        # Task 4: Age-Transition Features
        df = create_age_transition_features(df)
        
        # Task 5: Composite Risk Indices
        df = create_composite_risk_indices(df)
        
        # Task 6: Feature Hygiene
        df = perform_feature_hygiene(df)
        
        # Task 7: Output & Analysis
        save_and_analyze_output(df, OUTPUT_FILE)
        
        print(f"\n✅ Phase 2 completed successfully at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
    except Exception as e:
        print(f"\n❌ Pipeline failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
