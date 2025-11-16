import pandas as pd
import re # We need the regular expression library

# These are the 14 attribute names from heart-disease.names
COLUMN_NAMES = [
    'age',
    'sex',
    'cp',  # chest pain type
    'trestbps',  # resting blood pressure
    'chol',  # serum cholestoral in mg/dl
    'fbs',  # fasting blood sugar > 120 mg/dl
    'restecg',  # resting electrocardiographic results
    'thalach',  # maximum heart rate achieved
    'exang',  # exercise induced angina
    'oldpeak',  # ST depression induced by exercise
    'slope',  # the slope of the peak exercise ST segment
    'ca',  # number of major vessels (0-3) colored by flourosopy
    'thal',  # 3 = normal; 6 = fixed defect; 7 = reversable defect
    'target'  # the diagnosis of heart disease (0-4)
]

# These are the 0-based indices of the 14 attributes
# in the 76-attribute raw file.
# (e.g., 'age' is the 3rd item, so its index is 2)
COLUMN_INDICES = [2, 3, 8, 9, 11, 15, 18, 31, 37, 39, 40, 43, 50, 57]

def load_cleveland_data(filepath):
    """
    Loads the raw, multi-line 76-attribute data file.
    It parses the file manually because it's not a proper CSV
    and is separated by the word 'name'.
    """
    try:
        with open(filepath, 'r', encoding='latin1') as f:
            file_content = f.read()
    except FileNotFoundError:
        print(f"Error: The file '{filepath}' was not found.")
        return pd.DataFrame() # Return empty DataFrame
    except Exception as e:
        print(f"Error reading file: {e}")
        return pd.DataFrame()

    # Each record is separated by 'name' followed by whitespace
    records = re.split(r'name\s*', file_content)
    
    processed_data = []
    
    # Iterate over each record string
    for record_str in records:
        # Clean the string: replace newlines with spaces and strip whitespace
        record_str_clean = record_str.replace('\n', ' ').strip()
        
        # Split the clean string by one or more spaces
        attributes = re.split(r'\s+', record_str_clean)
        
        # We need at least 58 attributes to get all our data
        if len(attributes) >= 58:
            try:
                # Extract the 14 required values by their index
                extracted_values = [attributes[i] for i in COLUMN_INDICES]
                processed_data.append(extracted_values)
            except IndexError:
                # This will skip any malformed record fragments (like at the end)
                continue
    
    # Create the DataFrame
    df = pd.DataFrame(processed_data, columns=COLUMN_NAMES)
    
    # The file uses '?', '-9', and '-9.0' for missing data.
    # We must replace all of them with pandas' standard NaN.
    df = df.replace(['?', '-9', '-9.0'], pd.NA)
    
    # Convert all columns to numeric, as they are all strings now
    for col in df.columns:
        # 'coerce' will turn any conversion errors into NaN
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    # Drop any rows that are completely empty
    df = df.dropna(how='all')
    
    # The 'target' column (num) has values 0-4.
    # For binary classification, we change 1, 2, 3, 4 to just '1' (has disease)
    df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)

    # Convert columns with missing values to float for compatibility
    # (Pandas needs float to store NaN in numeric columns)
    for col in ['ca', 'thal']:
        df[col] = df[col].astype(float)
        
    return df

# --- Requirement 2: Data Understanding and Preprocessing ---

def get_feature_summary(df):
    """
    Generates the 'Features Identification and Summary' table.
    """
    
    # Create a list to hold data for our summary table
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
    
    # Convert the list of dictionaries to a DataFrame for nice printing
    summary_df = pd.DataFrame(summary_data)
    
    # Set 'Feature' as the index for a cleaner table
    summary_df = summary_df.set_index('Feature')
    
    return summary_df
def handle_missing_values(df):
    """
    Handles missing (NaN) values in the DataFrame by imputing them.
    - Numerical columns ('age', 'oldpeak', 'chol') are filled with the median.
    - Categorical columns ('restecg', 'slope', 'ca', 'thal') 
      are filled with the mode.
    """
    # Create a copy to avoid changing the original DataFrame
    df_clean = df.copy()
    
    print("Handling missing values...")
    
    # Impute numerical columns with MEDIAN
    # CORRECTED: Added 'chol'
    for col in ['age', 'oldpeak', 'chol']:
        if df_clean[col].isnull().sum() > 0: # Only impute if missing
            median_val = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(median_val)
            print(f"  > Filled {col} with median: {median_val}")

    # Impute categorical columns with MODE
    # CORRECTED: Only includes columns that actually have missing values
    for col in ['restecg', 'slope', 'ca', 'thal']:
        if df_clean[col].isnull().sum() > 0: # Only impute if missing
            # .mode()[0] gets the most frequent value
            mode_val = df_clean[col].mode()[0]
            df_clean[col] = df_clean[col].fillna(mode_val)
            print(f"  > Filled {col} with mode: {mode_val}")
            
    print("Missing values handled.")
    return df_clean

def get_numerical_statistics(df):
    """
    Computes and reports descriptive statistics for numerical features
    as required by the project.
    """
    print("Computing descriptive statistics for numerical features...")
    
    # Define the features that are semantically numerical (not categories)
    numerical_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    
    # Use .describe() to get most of the stats (mean, std, min, max, 50%(median))
    stats_df = df[numerical_cols].describe()
    
    # Add variance (which isn't in .describe())
    stats_df.loc['variance'] = df[numerical_cols].var()
    
    # Add range (which isn't in .describe())
    stats_df.loc['range'] = df[numerical_cols].max() - df[numerical_cols].min()
    
    # Rename '50%' to 'median' to match the requirement's wording
    stats_df = stats_df.rename(index={'50%': 'median'})
    
    # Reorder the rows to be more logical and match the requirement
    new_order = [
        'count', 'mean', 'median', 'std', 'variance', 
        'min', '25%', '75%', 'max', 'range'
    ]
    stats_df = stats_df.reindex(new_order)
    
    return stats_df