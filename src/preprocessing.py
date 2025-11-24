import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def load_firewall_data(filepath):
    """
    Loads the Internet Firewall dataset (log2.csv).
    
    Performs:
    1. CSV Loading.
    2. Column Name Cleaning (removes spaces and parentheses).
    3. Label Encoding for the target 'Action' column (allow/deny/drop/reset-both -> 0/1/2/3).
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: The file '{filepath}' was not found.")
        return pd.DataFrame()

    # --- Clean Column Names ---
    # Change "Source Port" to "Source_Port", "Elapsed Time (sec)" to "Elapsed_Time_sec"
    df.columns = [c.replace(' ', '_').replace('(', '').replace(')', '') for c in df.columns]
    
    # --- Multi-Class Encoding ---
    # The 'Action' column contains strings. We need integers for the neural network.
    le = LabelEncoder()
    df['Action'] = le.fit_transform(df['Action'])
    
    # Print the mapping so you know which integer represents which class
    # e.g., {0: 'allow', 1: 'deny', ...}
    mapping = dict(zip(le.transform(le.classes_), le.classes_))
    print("Target Class Mapping:", mapping)
    
    return df

def handle_missing_values(df):
    """
    Handles missing (NaN) values by imputing them.
    
    Strategy: Imputation with MEDIAN.
    Justification: Firewall data (bytes, packets, ports) often has skewed 
    distributions or outliers. The median is robust to outliers.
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
        
        # Count how many are missing
        missing_count = df_clean[col].isnull().sum()
        
        # Fill NaNs with the median
        df_clean[col] = df_clean[col].fillna(median_val)
        
        print(f"  > Filled {col} ({missing_count} missing) with median: {median_val}")
        
    print("Missing values handled.")
    return df_clean

def get_feature_summary(df):
    """
    Generates the 'Features Identification and Summary' table required by the project.
    """
    summary_data = []
    
    for col in df.columns:
        summary_data.append({
            'Feature': col,
            'Data Type': df[col].dtype,
            'Total Values': len(df[col]),
            'Unique Values': df[col].nunique(),
            'Missing (Null) Values': df[col].isnull().sum(),
            'Sample Value': df[col].iloc[0] # Get a representative sample
        })
    
    # Convert to DataFrame for nice printing
    summary_df = pd.DataFrame(summary_data)
    summary_df = summary_df.set_index('Feature')
    
    return summary_df

def get_numerical_statistics(df):
    """
    Computes descriptive statistics for numerical features including
    mean, median, std, variance, and range.
    """
    print("Computing descriptive statistics...")
    
    # All columns in this dataset are numerical (after encoding Action)
    feature_cols = [c for c in df.columns if c != 'Action']
    
    # Use describe() for standard stats
    stats_df = df[feature_cols].describe()
    
    # Add Variance and Range (not in describe())
    stats_df.loc['variance'] = df[feature_cols].var()
    stats_df.loc['range'] = df[feature_cols].max() - df[feature_cols].min()
    
    # Rename 50% to median
    stats_df = stats_df.rename(index={'50%': 'median'})
    
    # Reorder for clarity
    new_order = ['count', 'mean', 'median', 'std', 'variance', 'min', '25%', '75%', 'max', 'range']
    stats_df = stats_df.reindex(new_order)
    
    return stats_df

def balance_data(df, target_col='Action', target_count=20000):
    """
    Balances the dataset using a Hybrid Strategy:
    - Majority classes (> target_count) are UNDERSAMPLED (rows removed).
    - Minority classes (< target_count) are OVERSAMPLED (rows duplicated).
    
    Args:
        df: Input DataFrame.
        target_col: The column containing class labels.
        target_count: The desired number of samples per class. 
                      20,000 is a good balance for this specific dataset.
    """
    print(f"Balancing dataset classes to {target_count} samples each...")
    
    # 1. Get the class counts
    class_counts = df[target_col].value_counts()
    print(f"  > Original counts:\n{class_counts}")
    
    # 2. Separate and Resample
    balanced_dfs = []
    
    for class_label in class_counts.index:
        class_df = df[df[target_col] == class_label]
        current_count = len(class_df)
        
        if current_count > target_count:
            # UNDERSAMPLE: Randomly remove rows without replacement
            # This speeds up training by reducing the huge Class 0
            resampled_df = class_df.sample(n=target_count, replace=False, random_state=42)
            print(f"  > Class {class_label}: Undersampled {current_count} -> {target_count}")
            
        elif current_count < target_count:
            # OVERSAMPLE: Randomly duplicate rows
            # This fixes the invisible Class 3
            resampled_df = class_df.sample(n=target_count, replace=True, random_state=42)
            print(f"  > Class {class_label}: Oversampled {current_count} -> {target_count}")
            
        else:
            resampled_df = class_df
            
        balanced_dfs.append(resampled_df)
            
    # 3. Combine and Shuffle
    df_balanced = pd.concat(balanced_dfs).sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"  > New total samples: {len(df_balanced)}")
    return df_balanced

DATA_FILE = 'data/log2.csv' 
df = load_firewall_data(DATA_FILE)

# df = balance_data(df)

# 2. Generate summary of the raw data
summary_table_raw = get_feature_summary(df)
print("\n--- Feature Summary (Raw Data) ---")
print(summary_table_raw)