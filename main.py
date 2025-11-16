# Import all your functions
from src.preprocessing import (
    load_cleveland_data, get_feature_summary, 
    handle_missing_values, get_numerical_statistics
)
from src import visualizations 
from src.neural_network import NeuralNetwork
import numpy as np

# This is the main part of your script
if __name__ == "__main__":
    
    # --- Section 1 & 2: Dataset Selection and Understanding ---
    print("Running preprocessing steps...")

    # 1. Load the data (Updated file path)
    DATA_FILE = 'data/cleveland.data' 
    df = load_cleveland_data(DATA_FILE)
    
    # 2. Generate the feature summary table (on the raw data)
    summary_table_raw = get_feature_summary(df)
    print("\n--- Feature Summary (Before Cleaning) ---")
    print(summary_table_raw)

    # 3. Handle Missing Values
    df_clean = handle_missing_values(df)

    # 4. Generate a NEW summary table (to prove missing values are gone)
    summary_table_clean = get_feature_summary(df_clean)
    print("\n--- Feature Summary (After Cleaning) ---")
    print(summary_table_clean)

    # --- Requirement 2c: Statistical Characterization --- # <-- NEW SECTION
    stats_table = get_numerical_statistics(df_clean)
    print("\n--- Statistical Characterization of Numerical Data ---")
    print(stats_table.round(3)) # .round(3) for cleaner printing
    
    # --- Requirement 2b: Visual Data Exploration ---
    print("\nGenerating visual data exploration plots...")
    
    # 1. Bar Graph: Target Distribution (Updated save path)
    visualizations.plot_target_distribution(
        df_clean, 'target', 'plots/target_distribution.png')
    
    # 2. Histograms: Key numerical features (Updated save path)
    hist_columns = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    visualizations.plot_feature_histograms(
        df_clean, hist_columns, 'plots/feature_histograms.png')
    
    # 3. Heatmap: All feature correlations (Updated save path)
    visualizations.plot_correlation_heatmap(
        df_clean, 'plots/correlation_heatmap.png')
    
    # 4. Scatter Plots: Key relationships (Updated save path)
    scatter_y_cols = ['thalach', 'chol', 'trestbps']
    visualizations.plot_scatter_plots(
        df_clean, x_col='age', y_col_list=scatter_y_cols, 
        target_col='target', output_file='plots/scatter_plots.png')
    
    print(f"\nVisualizations saved to the '{'plots/'}' folder.")

    # --- Section 3: Model Implementation (Test) ---
    print("\n--- Testing Neural Network Initialization and Forward Pass ---")
    
    # N must be the number of features, which is 13
    # We get this by counting columns in our clean data, minus the 'target'
    N_features = len(df_clean.columns) - 1
    
    # 1. Initialize the network
    # We use N_features (13), 10 hidden, 1 output
    nn = NeuralNetwork(input_size=N_features, hidden_size=10, output_size=1)
    
    # 2. Create a dummy batch of data (e.g., 5 samples)
    # Shape should be (batch_size, N_features)
    dummy_batch = np.random.rand(5, N_features)
    
    # 3. Perform a forward pass
    print(f"Running forward pass on dummy batch of shape {dummy_batch.shape}...")
    try:
        predictions, cache = nn.forward_pass(dummy_batch)
        print("Forward pass successful.")
        print("Predictions output shape:", predictions.shape)
        print("Sample predictions:\n", predictions)
    except Exception as e:
        print(f"\n--- ERROR during forward pass ---")
        print(e)