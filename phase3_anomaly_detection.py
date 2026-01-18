"""
UIDAI Aadhaar Phase 3: System-Level OTP & Biometric Risk Anomaly Detection

This script identifies rare, meaningful, and persistent anomalies indicating:
- Elevated OTP reachability decay risk
- Severe age-transition biometric delays
- Combined multi-risk system stress

Author: ML Engineering Team
Date: January 2026
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
import warnings

warnings.filterwarnings('ignore')

# Configuration
INPUT_FILE = "Data/features_phase2.csv"
OUTPUT_FILE = "Data/anomaly_results_phase3.csv"

# Model parameters
IFOREST_CONTAMINATION = 0.02
IFOREST_RANDOM_STATE = 42
LOF_N_NEIGHBORS = 20
LOF_METRIC = 'euclidean'

# Anomaly thresholds
HIGH_RISK_PERCENTILE = 97  # Top 3%
PERSISTENCE_MONTHS = 3

# Features for anomaly detection
ANOMALY_FEATURES = [
    'OHRS',
    'ATGI',
    'mobile_update_volatility_3m',
    'mobile_update_spike_ratio',
    'age_transition_gap',
    'adult_share'
]

# Identifier columns to keep
ID_COLUMNS = ['month', 'state', 'district', 'pincode']


def print_section_header(title: str) -> None:
    """Print formatted section header."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def load_and_prepare_features(file_path: str) -> tuple:
    """
    Load Phase 2 features and prepare for anomaly detection.
    
    Args:
        file_path: Path to features_phase2.csv
        
    Returns:
        Tuple of (original_df, feature_matrix, feature_names)
    """
    print_section_header("TASK 1: Feature Selection & Preparation")
    
    print(f"\n📁 Loading feature data from: {file_path}")
    df = pd.read_csv(file_path)
    print(f"   ✅ Loaded {len(df):,} rows × {len(df.columns)} columns")
    
    # Verify required columns exist
    print(f"\n🔍 Verifying required features...")
    missing_features = [f for f in ANOMALY_FEATURES if f not in df.columns]
    if missing_features:
        raise ValueError(f"Missing required features: {missing_features}")
    
    missing_ids = [f for f in ID_COLUMNS if f not in df.columns]
    if missing_ids:
        raise ValueError(f"Missing required identifier columns: {missing_ids}")
    
    print(f"   ✅ All required features present")
    
    # Extract feature matrix
    print(f"\n📊 Selecting features for anomaly detection:")
    for feat in ANOMALY_FEATURES:
        print(f"      - {feat}")
    
    X = df[ANOMALY_FEATURES].copy()
    
    # Handle any remaining NaN or infinite values
    print(f"\n🧹 Cleaning feature matrix...")
    nan_count = X.isnull().sum().sum()
    inf_count = np.isinf(X).sum().sum()
    
    if nan_count > 0:
        print(f"   ⚠️  Found {nan_count} NaN values, filling with 0")
        X = X.fillna(0)
    
    if inf_count > 0:
        print(f"   ⚠️  Found {inf_count} infinite values, replacing with large finite values")
        X = X.replace([np.inf, -np.inf], [1e10, -1e10])
    
    print(f"   ✅ Feature matrix shape: {X.shape}")
    
    # Standardize features using z-score normalization
    print(f"\n📏 Standardizing features (z-score normalization)...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"   ✅ Features standardized (mean=0, std=1)")
    print(f"\n   Standardization statistics:")
    print(f"      Original mean: {X.mean().mean():.4f}")
    print(f"      Scaled mean:   {X_scaled.mean():.4f}")
    print(f"      Original std:  {X.std().mean():.4f}")
    print(f"      Scaled std:    {X_scaled.std():.4f}")
    
    return df, X_scaled, ANOMALY_FEATURES


def fit_isolation_forest(X: np.ndarray) -> tuple:
    """
    Fit Isolation Forest anomaly detection model.
    
    Args:
        X: Standardized feature matrix
        
    Returns:
        Tuple of (scores, labels)
    """
    print_section_header("TASK 2A: Isolation Forest Anomaly Detection")
    
    print(f"\n🌳 Training Isolation Forest...")
    print(f"   Parameters:")
    print(f"      - contamination: {IFOREST_CONTAMINATION} (expecting {IFOREST_CONTAMINATION*100}% anomalies)")
    print(f"      - random_state: {IFOREST_RANDOM_STATE}")
    
    # Fit model
    iforest = IsolationForest(
        contamination=IFOREST_CONTAMINATION,
        random_state=IFOREST_RANDOM_STATE,
        n_jobs=-1
    )
    
    # Predict: -1 for anomalies, 1 for normal
    labels = iforest.fit_predict(X)
    
    # Get anomaly scores (more negative = more anomalous)
    raw_scores = iforest.score_samples(X)
    
    # Normalize scores to [0, 1] range (1 = most anomalous)
    # Invert and scale so higher = more anomalous
    scores = 1 - ((raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min()))
    
    # Convert labels to readable format
    labels_text = np.where(labels == -1, 'anomaly', 'normal')
    
    print(f"\n   ✅ Model trained successfully")
    print(f"\n   📊 Detection Results:")
    anomaly_count = (labels == -1).sum()
    normal_count = (labels == 1).sum()
    print(f"      Anomalies detected: {anomaly_count:,} ({anomaly_count/len(labels)*100:.2f}%)")
    print(f"      Normal records:     {normal_count:,} ({normal_count/len(labels)*100:.2f}%)")
    
    print(f"\n   📊 Score Distribution:")
    print(f"      Min:  {scores.min():.4f}")
    print(f"      Mean: {scores.mean():.4f}")
    print(f"      Max:  {scores.max():.4f}")
    print(f"      Std:  {scores.std():.4f}")
    
    return scores, labels_text


def fit_local_outlier_factor(X: np.ndarray) -> tuple:
    """
    Fit Local Outlier Factor anomaly detection model.
    
    Args:
        X: Standardized feature matrix
        
    Returns:
        Tuple of (scores, labels)
    """
    print_section_header("TASK 2B: Local Outlier Factor (LOF) Detection")
    
    print(f"\n🎯 Training Local Outlier Factor...")
    print(f"   Parameters:")
    print(f"      - n_neighbors: {LOF_N_NEIGHBORS}")
    print(f"      - metric: {LOF_METRIC}")
    
    # Fit model
    lof = LocalOutlierFactor(
        n_neighbors=LOF_N_NEIGHBORS,
        metric=LOF_METRIC,
        contamination=IFOREST_CONTAMINATION,
        n_jobs=-1
    )
    
    # Predict: -1 for anomalies, 1 for normal
    labels = lof.fit_predict(X)
    
    # Get negative outlier factor scores
    raw_scores = lof.negative_outlier_factor_
    
    # Normalize scores to [0, 1] range (1 = most anomalous)
    # LOF scores are negative, more negative = more anomalous
    # Clip extreme values for normalization
    raw_scores_clipped = np.clip(raw_scores, -10, 0)
    scores = 1 - ((raw_scores_clipped - raw_scores_clipped.min()) / 
                  (raw_scores_clipped.max() - raw_scores_clipped.min()))
    
    # Convert labels to readable format
    labels_text = np.where(labels == -1, 'anomaly', 'normal')
    
    print(f"\n   ✅ Model trained successfully")
    print(f"\n   📊 Detection Results:")
    anomaly_count = (labels == -1).sum()
    normal_count = (labels == 1).sum()
    print(f"      Anomalies detected: {anomaly_count:,} ({anomaly_count/len(labels)*100:.2f}%)")
    print(f"      Normal records:     {normal_count:,} ({normal_count/len(labels)*100:.2f}%)")
    
    print(f"\n   📊 Score Distribution:")
    print(f"      Min:  {scores.min():.4f}")
    print(f"      Mean: {scores.mean():.4f}")
    print(f"      Max:  {scores.max():.4f}")
    print(f"      Std:  {scores.std():.4f}")
    
    return scores, labels_text


def create_composite_risk_score(iforest_scores: np.ndarray, 
                                 lof_scores: np.ndarray) -> tuple:
    """
    Create composite anomaly risk score and identify high-risk records.
    
    Args:
        iforest_scores: Isolation Forest scores
        lof_scores: LOF scores
        
    Returns:
        Tuple of (final_scores, anomaly_ranks, high_risk_flags)
    """
    print_section_header("TASK 3: Composite Risk Scoring")
    
    print(f"\n📊 Computing composite anomaly scores...")
    
    # Calculate mean of both scores
    final_scores = (iforest_scores + lof_scores) / 2
    
    # Rank all records (1 = highest risk)
    anomaly_ranks = pd.Series(final_scores).rank(method='min', ascending=False).astype(int)
    
    # Calculate threshold for top 3%
    threshold = np.percentile(final_scores, HIGH_RISK_PERCENTILE)
    high_risk_flags = final_scores >= threshold
    
    print(f"   ✅ Composite scores calculated")
    print(f"\n   📊 Final Anomaly Score Statistics:")
    print(f"      Min:       {final_scores.min():.4f}")
    print(f"      Mean:      {final_scores.mean():.4f}")
    print(f"      Median:    {np.median(final_scores):.4f}")
    print(f"      Max:       {final_scores.max():.4f}")
    print(f"      Std:       {final_scores.std():.4f}")
    
    print(f"\n   🚨 High-Risk Anomaly Flagging (Top {100-HIGH_RISK_PERCENTILE}%):")
    print(f"      Threshold score: {threshold:.4f}")
    print(f"      High-risk count: {high_risk_flags.sum():,} ({high_risk_flags.sum()/len(final_scores)*100:.2f}%)")
    
    return final_scores, anomaly_ranks, high_risk_flags


def identify_persistent_risk_zones(df: pd.DataFrame) -> pd.Series:
    """
    Identify pincodes with persistent high-risk anomalies over consecutive months.
    
    Args:
        df: DataFrame with high_risk_flag column
        
    Returns:
        Boolean Series indicating persistent risk zones
    """
    print_section_header("TASK 4: Temporal Persistence Analysis")
    
    print(f"\n⏱️  Analyzing temporal persistence of high-risk anomalies...")
    print(f"   Criterion: Pincodes in top 3% for ≥ {PERSISTENCE_MONTHS} consecutive months")
    
    # Sort by pincode and month
    df_sorted = df.sort_values(['pincode', 'month']).copy()
    
    # Group by pincode
    persistent_zones = []
    
    for pincode, group in df_sorted.groupby('pincode'):
        group = group.sort_values('month')
        
        # Check if pincode has enough months of data
        if len(group) < PERSISTENCE_MONTHS:
            persistent_zones.extend([False] * len(group))
            continue
        
        # Find consecutive high-risk months
        high_risk_values = group['high_risk_flag'].values
        
        # Check for consecutive sequences
        max_consecutive = 0
        current_consecutive = 0
        
        for val in high_risk_values:
            if val:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 0
        
        # Mark as persistent if has >= PERSISTENCE_MONTHS consecutive high-risk months
        is_persistent = max_consecutive >= PERSISTENCE_MONTHS
        persistent_zones.extend([is_persistent] * len(group))
    
    # Convert to Series aligned with original df order
    persistent_series = pd.Series(persistent_zones, index=df_sorted.index)
    persistent_series = persistent_series.reindex(df.index)
    
    print(f"\n   ✅ Persistence analysis complete")
    print(f"\n   📊 Results:")
    persistent_count = persistent_series.sum()
    persistent_pincodes = df[persistent_series]['pincode'].nunique()
    
    print(f"      Records in persistent risk zones: {persistent_count:,} ({persistent_count/len(df)*100:.2f}%)")
    print(f"      Unique pincodes with persistence: {persistent_pincodes:,}")
    
    return persistent_series


def generate_reason_codes(df: pd.DataFrame, feature_cols: list) -> pd.Series:
    """
    Generate explainable reason codes for high-risk anomalies.
    
    Args:
        df: DataFrame with features and high_risk_flag
        feature_cols: List of feature column names
        
    Returns:
        Series of reason codes (comma-separated tags)
    """
    print_section_header("TASK 5: Explainability - Reason Codes")
    
    print(f"\n💡 Generating reason codes for high-risk anomalies...")
    
    # Calculate global medians for comparison
    medians = df[feature_cols].median()
    
    print(f"\n   📊 Global feature medians (for comparison):")
    for feat in feature_cols:
        print(f"      {feat:35s}: {medians[feat]:.4f}")
    
    # Generate reason codes
    reason_codes = []
    
    for idx, row in df.iterrows():
        reasons = []
        
        # Only generate reasons for high-risk records
        if row.get('high_risk_flag', False):
            # Check ATGI (age-transition)
            if row['ATGI'] > medians['ATGI'] * 1.5:
                reasons.append("High age-transition delay")
            
            # Check age_transition_gap
            if row['age_transition_gap'] < medians['age_transition_gap'] * 1.5:
                reasons.append("Unusual biometric update gap")
            
            # Check mobile volatility
            if row['mobile_update_volatility_3m'] > medians['mobile_update_volatility_3m'] * 2:
                reasons.append("Sudden mobile update volatility")
            
            # Check mobile spike ratio
            if row['mobile_update_spike_ratio'] > medians['mobile_update_spike_ratio'] * 1.5:
                reasons.append("Mobile update spike detected")
            
            # Check adult share
            if row['adult_share'] > medians['adult_share'] * 2:
                reasons.append("High adult dependency")
            
            # Check OHRS
            if row['OHRS'] > medians['OHRS'] * 2:
                reasons.append("Elevated OTP decay risk")
            
            # If no specific reason triggered, use generic
            if not reasons:
                reasons.append("Multi-factor anomaly")
        
        reason_codes.append("; ".join(reasons) if reasons else "")
    
    reason_series = pd.Series(reason_codes, index=df.index)
    
    # Count reason occurrences
    print(f"\n   ✅ Reason codes generated")
    print(f"\n   📊 Most Common Reason Tags:")
    
    all_reasons = []
    for reasons in reason_codes:
        if reasons:
            all_reasons.extend([r.strip() for r in reasons.split(';')])
    
    from collections import Counter
    reason_counts = Counter(all_reasons)
    
    for reason, count in reason_counts.most_common(10):
        print(f"      {reason:40s}: {count:,} occurrences")
    
    return reason_series


def save_and_report_results(df: pd.DataFrame, output_path: str) -> None:
    """
    Save anomaly results and generate comprehensive report.
    
    Args:
        df: DataFrame with all results
        output_path: Path to output CSV file
    """
    print_section_header("TASK 6: Output & Reporting")
    
    # Select output columns
    output_columns = [
        'month', 'state', 'district', 'pincode',
        'iforest_score', 'lof_score', 'final_anomaly_score',
        'anomaly_rank', 'high_risk_flag', 'persistent_risk_zone',
        'reason_codes'
    ]
    
    # Verify all columns exist
    existing_cols = [col for col in output_columns if col in df.columns]
    
    print(f"\n💾 Saving anomaly results to: {output_path}")
    df[existing_cols].to_csv(output_path, index=False)
    
    import os
    file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
    print(f"   ✅ File saved successfully ({file_size:.2f} MB)")
    
    # Top 20 highest-risk pincodes
    print(f"\n🚨 TOP 20 HIGHEST-RISK PINCODES:")
    print(f"=" * 80)
    
    top_20 = df.nlargest(20, 'final_anomaly_score')
    
    display_cols = ['month', 'state', 'district', 'pincode', 
                   'final_anomaly_score', 'persistent_risk_zone', 'reason_codes']
    display_cols = [col for col in display_cols if col in top_20.columns]
    
    for i, (idx, row) in enumerate(top_20.iterrows(), 1):
        print(f"\n{i}. Pincode: {row['pincode']} | {row['state'].title()} - {row['district'].title()}")
        print(f"   Month: {row['month']}")
        print(f"   Anomaly Score: {row['final_anomaly_score']:.4f} (Rank #{row['anomaly_rank']})")
        print(f"   Persistent Risk: {'YES ⚠️' if row['persistent_risk_zone'] else 'No'}")
        if row['reason_codes']:
            print(f"   Reasons: {row['reason_codes']}")
    
    # Summary statistics
    print(f"\n" + "=" * 80)
    print(f"  📊 ANOMALY DETECTION SUMMARY")
    print(f"=" * 80)
    
    print(f"\n   Total Records Analyzed: {len(df):,}")
    print(f"\n   High-Risk Anomalies (Top 3%): {df['high_risk_flag'].sum():,}")
    print(f"   Persistent Risk Zones: {df['persistent_risk_zone'].sum():,}")
    print(f"   Unique Pincodes Flagged: {df[df['high_risk_flag']]['pincode'].nunique():,}")
    print(f"   Unique States Affected: {df[df['high_risk_flag']]['state'].nunique():,}")
    
    # Score distribution
    print(f"\n   📊 Anomaly Score Distribution:")
    print(f"      0.0 - 0.2: {(df['final_anomaly_score'] < 0.2).sum():,} ({(df['final_anomaly_score'] < 0.2).sum()/len(df)*100:.1f}%)")
    print(f"      0.2 - 0.4: {((df['final_anomaly_score'] >= 0.2) & (df['final_anomaly_score'] < 0.4)).sum():,} ({((df['final_anomaly_score'] >= 0.2) & (df['final_anomaly_score'] < 0.4)).sum()/len(df)*100:.1f}%)")
    print(f"      0.4 - 0.6: {((df['final_anomaly_score'] >= 0.4) & (df['final_anomaly_score'] < 0.6)).sum():,} ({((df['final_anomaly_score'] >= 0.4) & (df['final_anomaly_score'] < 0.6)).sum()/len(df)*100:.1f}%)")
    print(f"      0.6 - 0.8: {((df['final_anomaly_score'] >= 0.6) & (df['final_anomaly_score'] < 0.8)).sum():,} ({((df['final_anomaly_score'] >= 0.6) & (df['final_anomaly_score'] < 0.8)).sum()/len(df)*100:.1f}%)")
    print(f"      0.8 - 1.0: {(df['final_anomaly_score'] >= 0.8).sum():,} ({(df['final_anomaly_score'] >= 0.8).sum()/len(df)*100:.1f}%)")
    
    # Geographic distribution
    print(f"\n   🗺️  Geographic Distribution of High-Risk Anomalies:")
    high_risk_df = df[df['high_risk_flag']]
    if len(high_risk_df) > 0:
        state_counts = high_risk_df['state'].value_counts().head(10)
        for state, count in state_counts.items():
            print(f"      {state.title():30s}: {count:,} anomalies")
    
    print(f"\n" + "=" * 80)


def main():
    """Main execution pipeline for Phase 3."""
    
    print("=" * 80)
    print("  PHASE 3: SYSTEM-LEVEL OTP & BIOMETRIC RISK ANOMALY DETECTION")
    print("=" * 80)
    
    from datetime import datetime
    print(f"\nExecution started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Task 1: Load and prepare features
        df_original, X_scaled, feature_names = load_and_prepare_features(INPUT_FILE)
        
        # Task 2A: Isolation Forest
        iforest_scores, iforest_labels = fit_isolation_forest(X_scaled)
        
        # Task 2B: Local Outlier Factor
        lof_scores, lof_labels = fit_local_outlier_factor(X_scaled)
        
        # Task 3: Composite risk scoring
        final_scores, anomaly_ranks, high_risk_flags = create_composite_risk_score(
            iforest_scores, lof_scores
        )
        
        # Add results to dataframe
        df_results = df_original.copy()
        df_results['iforest_score'] = iforest_scores
        df_results['iforest_label'] = iforest_labels
        df_results['lof_score'] = lof_scores
        df_results['lof_label'] = lof_labels
        df_results['final_anomaly_score'] = final_scores
        df_results['anomaly_rank'] = anomaly_ranks
        df_results['high_risk_flag'] = high_risk_flags
        
        # Task 4: Temporal persistence analysis
        df_results['persistent_risk_zone'] = identify_persistent_risk_zones(df_results)
        
        # Task 5: Generate reason codes
        df_results['reason_codes'] = generate_reason_codes(df_results, ANOMALY_FEATURES)
        
        # Task 6: Save and report
        save_and_report_results(df_results, OUTPUT_FILE)
        
        print(f"\n" + "=" * 80)
        print(f"  ✅ PHASE 3 COMPLETE")
        print(f"=" * 80)
        print(f"\n   Anomaly detection system ready for governance and policy action")
        print(f"   Results feed into Phase 4: Dashboard & Monitoring System")
        
        print(f"\n✅ Phase 3 completed successfully at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
    except Exception as e:
        print(f"\n❌ Pipeline failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
