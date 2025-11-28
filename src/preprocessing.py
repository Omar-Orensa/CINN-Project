import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def load_diabetes_data(filepath):
    """
    Loads the Diabetes Health Indicators dataset.
    
    Performs:
    1. CSV Loading.
    2. checks for Target Column 'Diabetes_binary'.
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: The file '{filepath}' was not found.")
        return pd.DataFrame()

    # The dataset is clean, but let's ensure the target exists
    if 'Diabetes_binary' not in df.columns:
        print("Error: 'Diabetes_binary' column not found.")
        return df

    # --- Multi-Class Encoding (Strictly speaking, it's already 0.0/1.0) ---
    # We enforce integer type for the network
    df['Diabetes_binary'] = df['Diabetes_binary'].astype(int)
    
    print("Target Class Mapping: {0: 'No Diabetes', 1: 'Diabetes'}")
    
    return df

def handle_missing_values(df):
    """
    Handles missing (NaN) values by imputing them.
    """
    df_clean = df.copy()
    
    print("Handling missing values...")
    
    # Check which columns have missing values
    missing_cols = df_clean.columns[df_clean.isnull().any()].tolist()
    
    if not missing_cols:
        print("  > No missing values found (Dataset is clean).")
        return df_clean

    for col in missing_cols:
        # Calculate median (pandas automatically skips NaNs)
        median_val = df_clean[col].median()
        missing_count = df_clean[col].isnull().sum()
        df_clean[col] = df_clean[col].fillna(median_val)
        
        print(f"  > Filled {col} ({missing_count} missing) with median: {median_val}")
        
    print("Missing values handled.")
    return df_clean

def get_feature_summary(df):
    """
    Generates the 'Features Identification and Summary' table.
    """
    summary_data = []
    
    for col in df.columns:
        summary_data.append({
            'Feature': col,
            'Data Type': df[col].dtype,
            'Total Values': len(df[col]),
            'Unique Values': df[col].nunique(),
            'Missing (Null) Values': df[col].isnull().sum(),
            'Sample Value': df[col].iloc[0] 
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df = summary_df.set_index('Feature')
    
    return summary_df

def get_numerical_statistics(df):
    """
    Computes descriptive statistics for numerical features.
    """
    print("Computing descriptive statistics...")
    
    # Exclude the new target column
    feature_cols = [c for c in df.columns if c != 'Diabetes_binary']
    
    stats_df = df[feature_cols].describe()
    
    # Add Variance and Range
    stats_df.loc['variance'] = df[feature_cols].var()
    stats_df.loc['range'] = df[feature_cols].max() - df[feature_cols].min()
    
    stats_df = stats_df.rename(index={'50%': 'median'})
    
    new_order = ['count', 'mean', 'median', 'std', 'variance', 'min', '25%', '75%', 'max', 'range']
    stats_df = stats_df.reindex(new_order)
    
    return stats_df

def balance_data(df, target_col='Diabetes_binary', target_count=None):
    """
    Balances the dataset.
    Note: The '5050split' dataset is likely already balanced.
    If target_count is None, we won't alter the size, just return.
    """
    print(f"Checking class balance for column '{target_col}'...")
    
    class_counts = df[target_col].value_counts()
    print(f"  > Current counts:\n{class_counts}")
    
    if target_count is None:
        print("  > No target_count specified. Skipping balancing (assuming 50/50 split).")
        return df

    balanced_dfs = []
    for class_label in class_counts.index:
        class_df = df[df[target_col] == class_label]
        current_count = len(class_df)
        
        if current_count > target_count:
            resampled_df = class_df.sample(n=target_count, replace=False, random_state=42)
        elif current_count < target_count:
            resampled_df = class_df.sample(n=target_count, replace=True, random_state=42)
        else:
            resampled_df = class_df
            
        balanced_dfs.append(resampled_df)
            
    df_balanced = pd.concat(balanced_dfs).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"  > New total samples: {len(df_balanced)}")
    return df_balanced

DATA_FILE = 'data/diabetes_binary.csv' 
df = load_diabetes_data(DATA_FILE)

# df = balance_data(df)

# 2. Generate summary of the raw data
summary_table_raw = get_feature_summary(df)
print("\n--- Feature Summary (Raw Data) ---")
print(summary_table_raw)