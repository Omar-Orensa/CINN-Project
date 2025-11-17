import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Import all our custom modules
from src.preprocessing import (
    load_cleveland_data, get_feature_summary, 
    handle_missing_values, get_numerical_statistics
)
from src import visualizations
from src.neural_network import NeuralNetwork
from src.metrics import error_calculation, calculate_accuracy

# This is the main part of your script
if __name__ == "__main__":
    
    # --- Hyperparameters ---
    # You can tune these
    LEARNING_RATE = 0.01
    EPOCHS = 100  # Project minimum is 10, but 100+ is better
    BATCH_SIZE = 100 # Project requirement
    
    # --- Section 1 & 2: Dataset Selection and Understanding ---
    print("Running preprocessing steps...")

    # 1. Load the data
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

    print("\n--- Checking for Duplicate Rows ---")
    
    # 1. Count duplicate rows
    duplicate_count = df_clean.duplicated().sum()
    print(f"   > Found {duplicate_count} duplicate rows.")
    
    # 2. Remove duplicates if any exist
    if duplicate_count > 0:
        df_clean = df_clean.drop_duplicates(keep='first').reset_index(drop=True)
        print(f"   > Duplicates removed. New total samples: {len(df_clean)}")


    # 5. Statistical Characterization
    stats_table = get_numerical_statistics(df_clean)
    print("\n--- Statistical Characterization of Numerical Data ---")
    print(stats_table.round(3))
    
    # 6. Visual Data Exploration
    print("\nGenerating visual data exploration plots...")
    visualizations.plot_target_distribution(
        df_clean, 'target', 'plots/target_distribution.png')
    hist_columns = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    visualizations.plot_feature_histograms(
        df_clean, hist_columns, 'plots/feature_histograms.png')
    visualizations.plot_correlation_heatmap(
        df_clean, 'plots/correlation_heatmap.png')
    scatter_y_cols = ['thalach', 'chol', 'trestbps']
    visualizations.plot_scatter_plots(
        df_clean, x_col='age', y_col_list=scatter_y_cols, 
        target_col='target', output_file='plots/scatter_plots.png')
    print(f"\nVisualizations saved to the '{'plots/'}' folder.")

    # --- Section 3: Data Partitioning & Scaling ---
    print("\n--- Partitioning and Scaling Data ---")

    # 1. Separate features (X) and target (y)
    X = df_clean.drop('target', axis=1)
    y = df_clean['target']
    y = y.values.reshape(-1, 1) # Reshape for calculations

    # 2. Split into 70% Train and 30% (Val + Test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    # 3. Split the 30% into 20% Validation and 10% Test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(10/30), random_state=42, stratify=y_temp
    )

    # 4. Scale the data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    print(f"   > Total samples: {len(X)}")
    print(f"   > Training set:  {X_train.shape} (70%)")
    print(f"   > Validation set: {X_val.shape} (20%)")
    print(f"   > Test set:      {X_test.shape} (10%)")
    
    # --- Section 3: Model Implementation and Training ---
    
    # 1. Initialize the network
    N_features = X_train.shape[1]
    nn = NeuralNetwork(input_size=N_features, hidden_size=10, output_size=1)

    # 2. Train the network
    history = nn.train(
        X_train, y_train, 
        X_val, y_val, 
        epochs=EPOCHS, 
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE
    )

    # --- Section 3: Reporting & Visualization ---
    print("\n--- Generating Final Training Plots ---")
    visualizations.plot_training_history(history, 'plots/training_history.png')
    print(f"Training history plots saved to '{'plots/'}'.")

    # --- Section 3: Final Testing ---
    print("\n--- Final Model Evaluation on Test Set ---")
    
    # 1. Run the "Testing Function"
    test_preds, _ = nn.forward_pass(X_test)
    _, test_loss = nn.evaluate(X_test, y_test)
    test_accuracy = calculate_accuracy(test_preds, y_test)
    
    # 2. Report final results
    print(f"   > Final Test Loss: {test_loss:.4f}")
    print(f"   > Final Test Accuracy: {test_accuracy:.2f}%")

    print("\n--- Project Pipeline Complete ---")