import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Import all our custom modules
from src.preprocessing import (
    balance_data, load_firewall_data, get_feature_summary, 
    handle_missing_values, get_numerical_statistics
)
from src import visualizations
from src.neural_network import NeuralNetwork,test_TestSet_Random1
from src.metrics import error_Random1, calculate_accuracy

# This is the main part of your script
if __name__ == "__main__":
    
    # --- Hyperparameters ---
    LEARNING_RATE = 0.05
    EPOCHS = 50
    BATCH_SIZE = 100 # Requirement
    
    # --- Section 1 & 2: Dataset Selection and Understanding ---
    print("Running preprocessing steps...")

    # 1. Load the Firewall data (Multi-class)
    DATA_FILE = 'data/log2.csv' 
    df = load_firewall_data(DATA_FILE)

    df = balance_data(df)
    
    # 2. Generate summary of the raw data
    summary_table_raw = get_feature_summary(df)
    print("\n--- Feature Summary (Raw Data) ---")
    print(summary_table_raw)

    # 3. Handle Missing Values (Requirement)
    # Even if the dataset is clean, we must call this to satisfy the requirement.
    df_clean = handle_missing_values(df)

    # 4. Verify cleaning with a new summary
    summary_table_clean = get_feature_summary(df_clean)
    print("\n--- Feature Summary (After Cleaning) ---")
    print(summary_table_clean)

    # 5. Statistical Characterization
    stats_table = get_numerical_statistics(df_clean)
    print("\n--- Statistical Characterization of Numerical Data ---")
    print(stats_table.round(3))
    
    # 6. Visual Data Exploration
    print("\nGenerating visual data exploration plots...")
    
    # Target Distribution
    visualizations.plot_target_distribution(
        df_clean, 'Action', 'plots/target_distribution.png')
    
    # Histograms
    hist_columns = ['Bytes', 'Elapsed_Time_sec', 'Packets', 'Source_Port', 'NAT_Source_Port']
    visualizations.plot_feature_histograms(
        df_clean, hist_columns, 'plots/feature_histograms.png')
    
    # Heatmap
    visualizations.plot_correlation_heatmap(
        df_clean, 'plots/correlation_heatmap.png')
    
    # Scatter Plots
    scatter_y_cols = ['Elapsed_Time_sec', 'Packets']
    visualizations.plot_scatter_plots(
        df_clean, x_col='Bytes', y_col_list=scatter_y_cols, 
        target_col='Action', output_file='plots/scatter_plots.png')
        
    print(f"\nVisualizations saved to the '{'plots/'}' folder.")

    # --- Section 3: Data Partitioning & Scaling ---
    print("\n--- Partitioning and Scaling Data ---")

    # 1. Separate features (X) and target (y)
    X = df_clean.drop('Action', axis=1)
    y = df_clean['Action'].values # Keep as 1D array for stratify
    
    # 2. Split into 70% Train and 30% (Val + Test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # 3. Split the 30% into 20% Validation and 10% Test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(10/30), random_state=42, stratify=y_temp
    )

    # Reshape y for the network (m, 1)
    y_train = y_train.reshape(-1, 1)
    y_val = y_val.reshape(-1, 1)
    y_test = y_test.reshape(-1, 1)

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
    num_classes = len(np.unique(y))
    print(f"   > Detected {num_classes} output classes.")
    
    nn = NeuralNetwork(input_size=N_features, hidden_size=10, output_size=num_classes)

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

    # ... (rest of main.py) ...

    # --- Section 3: Final Testing ---
    print("\n--- Final Model Evaluation on Test Set ---")
    
    # 1. Run the "Testing Function" as required
    # We pass the data as a tuple (labeled_input_matrix) and the trained params (weights_matrix)
    error_vector, test_loss = test_TestSet_Random1((X_test, y_test), nn.params)
    
    # We still calculate accuracy for reporting, though the function only requires returning error
    test_preds, _ = nn.forward_pass(X_test)
    test_accuracy = calculate_accuracy(test_preds, y_test)
    
    # 2. Report final results
    print(f"   > Final Test Loss: {test_loss:.4f}")
    print(f"   > Final Test Accuracy: {test_accuracy:.2f}%")

    print("\n--- Project Pipeline Complete ---")