"""
UIDAI Aadhaar Multi-Source Data Ingestion & Harmonisation Pipeline
Phase 1: Data Engineering

This script combines enrolment, demographic, and biometric update data
into a single aggregated master dataset at monthly granularity.

Author: Data Engineering Team
Date: January 2026
"""

import pandas as pd
import numpy as np
import glob
import os
from datetime import datetime
from typing import Dict, List, Tuple

# Configuration
DATA_DIR = "Data"
ENROLMENT_DIR = os.path.join(DATA_DIR, "api_data_aadhar_enrolment")
DEMOGRAPHIC_DIR = os.path.join(DATA_DIR, "api_data_aadhar_demographic")
BIOMETRIC_DIR = os.path.join(DATA_DIR, "api_data_aadhar_biometric")
OUTPUT_FILE = os.path.join(DATA_DIR, "master_table_phase1.csv")


def print_section_header(title: str) -> None:
    """Print formatted section header for better output readability."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def load_csv_files(directory: str, dataset_name: str) -> pd.DataFrame:
    """
    Load and concatenate all CSV files from a directory.
    
    Args:
        directory: Path to directory containing CSV files
        dataset_name: Name of dataset for logging purposes
        
    Returns:
        Concatenated DataFrame
    """
    print(f"\n📁 Loading {dataset_name} data from: {directory}")
    
    # Find all CSV files
    csv_files = glob.glob(os.path.join(directory, "*.csv"))
    csv_files.sort()  # Sort for consistent ordering
    
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {directory}")
    
    print(f"   Found {len(csv_files)} CSV file(s)")
    
    # Load and concatenate all files
    dataframes = []
    for i, file_path in enumerate(csv_files, 1):
        df = pd.read_csv(file_path)
        dataframes.append(df)
        print(f"   - File {i}: {os.path.basename(file_path)} ({len(df):,} rows)")
    
    # Concatenate all dataframes
    combined_df = pd.concat(dataframes, ignore_index=True)
    print(f"\n   ✅ Total rows loaded: {len(combined_df):,}")
    
    return combined_df


def inspect_schema(df: pd.DataFrame, dataset_name: str) -> None:
    """
    Print schema information for a dataset.
    
    Args:
        df: DataFrame to inspect
        dataset_name: Name of dataset for logging
    """
    print(f"\n📋 Schema for {dataset_name}:")
    print(f"   Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"\n   Columns and Data Types:")
    for col, dtype in df.dtypes.items():
        print(f"      - {col:30s} : {dtype}")
    
    # Identify key column types
    print(f"\n   🔍 Column Analysis:")
    
    # Date columns
    date_cols = [col for col in df.columns if 'date' in col.lower()]
    if date_cols:
        print(f"      Date column(s): {', '.join(date_cols)}")
    
    # Geography columns
    geo_cols = [col for col in df.columns if col.lower() in ['state', 'district', 'pincode']]
    if geo_cols:
        print(f"      Geography columns: {', '.join(geo_cols)}")
    
    # Age-wise columns
    age_cols = [col for col in df.columns if 'age' in col.lower() or 
                col.startswith('demo_') or col.startswith('bio_')]
    if age_cols:
        print(f"      Age/Count columns: {', '.join(age_cols)}")


def clean_dataset(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """
    Clean and standardize a dataset.
    
    Operations:
    - Convert date strings to datetime
    - Derive month column (YYYY-MM)
    - Standardize text columns (lowercase, strip whitespace)
    - Convert pincode to string
    - Handle trailing underscores in column names
    - Drop rows with missing geography
    - Remove duplicates
    
    Args:
        df: DataFrame to clean
        dataset_name: Name of dataset for logging
        
    Returns:
        Cleaned DataFrame
    """
    print(f"\n🧹 Cleaning {dataset_name} data...")
    df_clean = df.copy()
    initial_rows = len(df_clean)
    
    # 1. Convert date column to datetime
    if 'date' in df_clean.columns:
        print(f"   Converting date column (format: DD-MM-YYYY)...")
        df_clean['date'] = pd.to_datetime(df_clean['date'], format='%d-%m-%Y', errors='coerce')
        
        # Drop rows with invalid dates
        invalid_dates = df_clean['date'].isna().sum()
        if invalid_dates > 0:
            print(f"   ⚠️  Dropping {invalid_dates} rows with invalid dates")
            df_clean = df_clean.dropna(subset=['date'])
        
        # Derive month column
        df_clean['month'] = df_clean['date'].dt.to_period('M').astype(str)
        print(f"   ✅ Derived 'month' column (YYYY-MM format)")
    
    # 2. Standardize text columns (state, district)
    if 'state' in df_clean.columns:
        print(f"   Standardizing 'state' column...")
        df_clean['state'] = df_clean['state'].astype(str).str.strip().str.lower()
    
    if 'district' in df_clean.columns:
        print(f"   Standardizing 'district' column...")
        df_clean['district'] = df_clean['district'].astype(str).str.strip().str.lower()
    
    # 3. Convert pincode to string
    if 'pincode' in df_clean.columns:
        print(f"   Converting 'pincode' to string...")
        df_clean['pincode'] = df_clean['pincode'].astype(str).str.strip()
    
    # 4. Handle trailing underscores in column names
    # (e.g., demo_age_17_ or bio_age_17_)
    renamed_cols = {}
    for col in df_clean.columns:
        if col.endswith('_') and 'age' in col:
            new_col = col.rstrip('_') + '_plus'
            renamed_cols[col] = new_col
    
    if renamed_cols:
        df_clean = df_clean.rename(columns=renamed_cols)
        print(f"   ✅ Renamed columns with trailing underscores:")
        for old, new in renamed_cols.items():
            print(f"      {old} → {new}")
    
    # 5. Drop rows with missing geography
    geo_cols = ['state', 'district', 'pincode']
    existing_geo_cols = [col for col in geo_cols if col in df_clean.columns]
    
    if existing_geo_cols:
        before_drop = len(df_clean)
        # Drop rows where any geography column is null or 'nan' string
        for col in existing_geo_cols:
            df_clean = df_clean[df_clean[col].notna()]
            df_clean = df_clean[df_clean[col] != 'nan']
        
        dropped_geo = before_drop - len(df_clean)
        if dropped_geo > 0:
            print(f"   ⚠️  Dropped {dropped_geo} rows with missing geography")
    
    # 6. Remove duplicate rows
    before_dedup = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    duplicates_removed = before_dedup - len(df_clean)
    if duplicates_removed > 0:
        print(f"   ⚠️  Removed {duplicates_removed} duplicate rows")
    
    final_rows = len(df_clean)
    rows_lost = initial_rows - final_rows
    print(f"\n   📊 Cleaning Summary:")
    print(f"      Initial rows: {initial_rows:,}")
    print(f"      Final rows:   {final_rows:,}")
    print(f"      Rows removed: {rows_lost:,} ({rows_lost/initial_rows*100:.2f}%)")
    
    return df_clean


def aggregate_dataset(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """
    Aggregate dataset to monthly granularity at (month, state, district, pincode) level.
    
    Args:
        df: DataFrame to aggregate
        dataset_name: Name of dataset for logging
        
    Returns:
        Aggregated DataFrame
    """
    print(f"\n📊 Aggregating {dataset_name} to monthly granularity...")
    
    # Define grouping columns
    group_cols = ['month', 'state', 'district', 'pincode']
    
    # Identify numeric columns to sum (age-wise counts)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Exclude any ID or non-summable columns if they exist
    sum_cols = [col for col in numeric_cols if 'age' in col.lower() or 
                col.startswith('demo_') or col.startswith('bio_') or 
                col.startswith('enroll_')]
    
    print(f"   Grouping by: {', '.join(group_cols)}")
    print(f"   Summing columns: {', '.join(sum_cols)}")
    
    # Aggregate
    df_agg = df.groupby(group_cols, as_index=False)[sum_cols].sum()
    
    print(f"\n   📊 Aggregation Summary:")
    print(f"      Rows before: {len(df):,}")
    print(f"      Rows after:  {len(df_agg):,}")
    print(f"      Compression: {len(df)/len(df_agg):.2f}x")
    
    return df_agg


def harmonize_enrolment_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Harmonize enrolment dataset age bucket columns.
    
    Mapping:
    - age_0_5 → enroll_0_5
    - age_5_17 → enroll_5_17
    - age_18_greater → enroll_18_plus
    
    Args:
        df: Enrolment DataFrame
        
    Returns:
        DataFrame with harmonized column names
    """
    print(f"\n🔄 Harmonizing enrolment age buckets...")
    
    rename_map = {
        'age_0_5': 'enroll_0_5',
        'age_5_17': 'enroll_5_17',
        'age_18_greater': 'enroll_18_plus'
    }
    
    df_harmonized = df.rename(columns=rename_map)
    
    print(f"   Column mappings applied:")
    for old, new in rename_map.items():
        if old in df.columns:
            print(f"      {old:20s} → {new}")
    
    return df_harmonized


def harmonize_demographic_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Harmonize demographic dataset age bucket columns.
    
    Note: Assuming all demographic updates are mobile-related.
    
    Mapping:
    - demo_age_5_17 → demo_mobile_5_17
    - demo_age_17_plus → demo_mobile_18_plus
    
    Args:
        df: Demographic DataFrame
        
    Returns:
        DataFrame with harmonized column names
    """
    print(f"\n🔄 Harmonizing demographic age buckets (mobile updates)...")
    
    rename_map = {
        'demo_age_5_17': 'demo_mobile_5_17',
        'demo_age_17_plus': 'demo_mobile_18_plus'
    }
    
    df_harmonized = df.rename(columns=rename_map)
    
    print(f"   Column mappings applied:")
    for old, new in rename_map.items():
        if old in df.columns:
            print(f"      {old:25s} → {new}")
    
    return df_harmonized


def harmonize_biometric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Harmonize biometric dataset age bucket columns.
    
    Mapping:
    - bio_age_5_17 → bio_5_17
    - bio_age_17_plus → bio_18_plus
    
    Args:
        df: Biometric DataFrame
        
    Returns:
        DataFrame with harmonized column names
    """
    print(f"\n🔄 Harmonizing biometric age buckets...")
    
    rename_map = {
        'bio_age_5_17': 'bio_5_17',
        'bio_age_17_plus': 'bio_18_plus'
    }
    
    df_harmonized = df.rename(columns=rename_map)
    
    print(f"   Column mappings applied:")
    for old, new in rename_map.items():
        if old in df.columns:
            print(f"      {old:20s} → {new}")
    
    return df_harmonized


def merge_datasets(df_enrol: pd.DataFrame, 
                   df_demo: pd.DataFrame, 
                   df_bio: pd.DataFrame) -> pd.DataFrame:
    """
    Merge all three datasets using left joins on (month, state, district, pincode).
    
    Args:
        df_enrol: Enrolment DataFrame (base table)
        df_demo: Demographic DataFrame
        df_bio: Biometric DataFrame
        
    Returns:
        Merged DataFrame
    """
    print(f"\n🔗 Merging datasets...")
    
    merge_keys = ['month', 'state', 'district', 'pincode']
    print(f"   Merge keys: {', '.join(merge_keys)}")
    
    # Start with enrolment as base
    print(f"\n   Base table (Enrolment): {len(df_enrol):,} rows")
    master = df_enrol.copy()
    
    # Merge demographic data
    print(f"   Merging Demographic data ({len(df_demo):,} rows)...")
    before_merge = len(master)
    master = master.merge(df_demo, on=merge_keys, how='left')
    
    if len(master) != before_merge:
        print(f"   ⚠️  Warning: Row count changed after demographic merge!")
        print(f"      Before: {before_merge:,}, After: {len(master):,}")
    else:
        print(f"   ✅ Merge successful, no row duplication")
    
    # Merge biometric data
    print(f"\n   Merging Biometric data ({len(df_bio):,} rows)...")
    before_merge = len(master)
    master = master.merge(df_bio, on=merge_keys, how='left')
    
    if len(master) != before_merge:
        print(f"   ⚠️  Warning: Row count changed after biometric merge!")
        print(f"      Before: {before_merge:,}, After: {len(master):,}")
    else:
        print(f"   ✅ Merge successful, no row duplication")
    
    # Fill missing values with zeros
    print(f"\n   Filling missing values with zeros...")
    numeric_cols = master.select_dtypes(include=[np.number]).columns
    master[numeric_cols] = master[numeric_cols].fillna(0)
    
    print(f"\n   📊 Final merged dataset: {len(master):,} rows × {len(master.columns)} columns")
    
    return master


def perform_quality_checks(df: pd.DataFrame, dataset_name: str = "Master Dataset") -> None:
    """
    Perform comprehensive data quality checks.
    
    Args:
        df: DataFrame to check
        dataset_name: Name of dataset for logging
    """
    print(f"\n🔍 Data Quality Checks: {dataset_name}")
    
    # 1. Shape
    print(f"\n   📏 Shape:")
    print(f"      Rows: {df.shape[0]:,}")
    print(f"      Columns: {df.shape[1]}")
    
    # 2. Missing values
    print(f"\n   ❓ Missing Values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print(f"      ✅ No missing values")
    else:
        missing_cols = missing[missing > 0].sort_values(ascending=False)
        for col, count in missing_cols.items():
            pct = count / len(df) * 100
            print(f"      {col:30s}: {count:,} ({pct:.2f}%)")
    
    # 3. Descriptive statistics for numeric columns
    print(f"\n   📊 Descriptive Statistics (Numeric Columns):")
    numeric_df = df.select_dtypes(include=[np.number])
    if not numeric_df.empty:
        stats = numeric_df.describe()
        print(stats.to_string())
    else:
        print(f"      No numeric columns found")
    
    # 4. Unique counts for geography
    print(f"\n   🌍 Geographic Coverage:")
    if 'state' in df.columns:
        print(f"      Unique States:    {df['state'].nunique():,}")
    if 'district' in df.columns:
        print(f"      Unique Districts: {df['district'].nunique():,}")
    if 'pincode' in df.columns:
        print(f"      Unique Pincodes:  {df['pincode'].nunique():,}")
    
    # 5. Time range
    if 'month' in df.columns:
        print(f"\n   📅 Time Coverage:")
        print(f"      Months covered: {df['month'].nunique()}")
        print(f"      Range: {df['month'].min()} to {df['month'].max()}")


def save_and_preview_output(df: pd.DataFrame, output_path: str) -> None:
    """
    Save final dataset to CSV and display preview.
    
    Args:
        df: DataFrame to save
        output_path: Path to output CSV file
    """
    print(f"\n💾 Saving output to: {output_path}")
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
    print(f"   ✅ File saved successfully ({file_size:.2f} MB)")
    
    # Display preview
    print(f"\n👀 Preview - First 10 rows:")
    print(df.head(10).to_string())
    
    # Generate summary
    print(f"\n" + "=" * 80)
    print(f"  📝 FINAL SUMMARY")
    print(f"=" * 80)
    
    if 'month' in df.columns:
        time_range = f"{df['month'].min()} to {df['month'].max()}"
        months = df['month'].nunique()
    else:
        time_range = "N/A"
        months = 0
    
    total_rows = len(df)
    
    states = df['state'].nunique() if 'state' in df.columns else 0
    districts = df['district'].nunique() if 'district' in df.columns else 0
    pincodes = df['pincode'].nunique() if 'pincode' in df.columns else 0
    total_geo_units = states + districts + pincodes
    
    print(f"\n   Time Range Covered:    {time_range} ({months} months)")
    print(f"   Total Rows:            {total_rows:,}")
    print(f"   Total Geographic Units:")
    print(f"      - States:           {states:,}")
    print(f"      - Districts:        {districts:,}")
    print(f"      - Pincodes:         {pincodes:,}")
    print(f"      - Total:            {total_geo_units:,}")
    print(f"\n   Dataset ready for Phase 2: Feature Engineering & ML Modeling")
    print(f"\n" + "=" * 80)


def main():
    """Main execution pipeline."""
    
    print_section_header("PHASE 1: UIDAI AADHAAR DATA INGESTION & HARMONISATION")
    print(f"\nExecution started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # ====================
        # TASK 1: File Discovery & Loading
        # ====================
        print_section_header("TASK 1: File Discovery & Loading")
        
        df_enrol_raw = load_csv_files(ENROLMENT_DIR, "Enrolment")
        df_demo_raw = load_csv_files(DEMOGRAPHIC_DIR, "Demographic")
        df_bio_raw = load_csv_files(BIOMETRIC_DIR, "Biometric")
        
        # ====================
        # TASK 2: Schema Inspection
        # ====================
        print_section_header("TASK 2: Schema Inspection")
        
        inspect_schema(df_enrol_raw, "Enrolment")
        inspect_schema(df_demo_raw, "Demographic")
        inspect_schema(df_bio_raw, "Biometric")
        
        # ====================
        # TASK 3: Data Cleaning
        # ====================
        print_section_header("TASK 3: Data Cleaning")
        
        df_enrol_clean = clean_dataset(df_enrol_raw, "Enrolment")
        df_demo_clean = clean_dataset(df_demo_raw, "Demographic")
        df_bio_clean = clean_dataset(df_bio_raw, "Biometric")
        
        # ====================
        # TASK 4: Aggregation
        # ====================
        print_section_header("TASK 4: Monthly Aggregation")
        
        df_enrol_agg = aggregate_dataset(df_enrol_clean, "Enrolment")
        df_demo_agg = aggregate_dataset(df_demo_clean, "Demographic")
        df_bio_agg = aggregate_dataset(df_bio_clean, "Biometric")
        
        # ====================
        # TASK 5: Age Bucket Harmonisation
        # ====================
        print_section_header("TASK 5: Age Bucket Harmonisation")
        
        df_enrol_harmonized = harmonize_enrolment_columns(df_enrol_agg)
        df_demo_harmonized = harmonize_demographic_columns(df_demo_agg)
        df_bio_harmonized = harmonize_biometric_columns(df_bio_agg)
        
        # ====================
        # TASK 6: Dataset Merge
        # ====================
        print_section_header("TASK 6: Dataset Merge")
        
        master_df = merge_datasets(df_enrol_harmonized, df_demo_harmonized, df_bio_harmonized)
        
        # ====================
        # TASK 7: Data Quality Checks
        # ====================
        print_section_header("TASK 7: Data Quality Checks")
        
        perform_quality_checks(master_df, "Master Table - Phase 1")
        
        # ====================
        # TASK 8: Output
        # ====================
        print_section_header("TASK 8: Save & Preview Output")
        
        save_and_preview_output(master_df, OUTPUT_FILE)
        
        print(f"\n✅ Pipeline completed successfully at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
    except Exception as e:
        print(f"\n❌ Pipeline failed with error: {str(e)}")
        raise


if __name__ == "__main__":
    main()
