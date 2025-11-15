# Import all your functions
from preprocessing import load_cleveland_data, get_feature_summary, handle_missing_values
import visualizations
# This is the main part of your script
if __name__ == "__main__":
    
    # --- Section 1 & 2: Dataset Selection and Understanding ---
    print("Running preprocessing steps...")

    # 1. Load the data
    DATA_FILE = 'cleveland.data'
    df = load_cleveland_data(DATA_FILE)

    # 2. Generate the feature summary table
    summary_table = get_feature_summary(df)
    
    print("\n--- Feature Identification and Summary ---")
    print(summary_table)

    print("\n--- Dataset Head ---")
    print(df.head())
    print("\n-------------------------------")

    # 3. Handle Missing Values
    df_clean = handle_missing_values(df)

    # 4. Generate a NEW summary table (This is the table for the new df)
    summary_table_clean = get_feature_summary(df_clean)
    print("\n--- Feature Summary (After Cleaning) ---")
    print(summary_table_clean) # <--- This prints your new table
    print("\n-------------------------------")
    print("\nGenerating visual data exploration plots...")

    # Call the plotting functions from visualizations.py
    # We pass 'df_clean' to all of them.
    
    # 1. Bar Graph: Target Distribution
    visualizations.plot_target_distribution(
        df_clean, 'target', 'target_distribution.png')
    
    # 2. Histograms: Key numerical features
    hist_columns = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    visualizations.plot_feature_histograms(
        df_clean, hist_columns, 'feature_histograms.png')
    
    # 3. Heatmap: All feature correlations
    visualizations.plot_correlation_heatmap(
        df_clean, 'correlation_heatmap.png')
    
    # 4. Scatter Plots: Key relationships
    scatter_y_cols = ['thalach', 'chol', 'trestbps']
    visualizations.plot_scatter_plots(
        df_clean, x_col='age', y_col_list=scatter_y_cols, 
        target_col='target', output_file='scatter_plots.png')
    
    print("\nVisualizations saved as .png files in your project folder.")