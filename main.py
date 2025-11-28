import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Import all our custom modules
from src.preprocessing import (
    balance_data, load_diabetes_data, get_feature_summary, 
    handle_missing_values, get_numerical_statistics
)
from src import visualizations
from src.neural_network import NeuralNetwork, test_TestSet_Random1
from src.metrics import calculate_accuracy

if __name__ == "__main__":
    
    np.random.seed(42)  # For reproducibility
    # --- Hyperparameters ---
    LEARNING_RATE = 0.001
    EPOCHS = 300
    BATCH_SIZE = 100
    
    # --- Section 1 & 2: Dataset Selection and Understanding ---
    print("Running preprocessing steps...")

    # 1. Load the Diabetes data
    DATA_FILE = 'data/diabetes_binary.csv'
    df = load_diabetes_data(DATA_FILE)

    # 2. Balance Data (Optional check)
    df = balance_data(df, target_col='Diabetes_binary', target_count=None)
    
    # 3. Generate summary
    print("\n--- Feature Summary ---")
    print(get_feature_summary(df))

    # 4. Handle Missing Values
    df_clean = handle_missing_values(df)
    
    # --- Section 2: Visual Data Exploration (CODE INSERTED HERE) ---
    print("\nGenerating visual data exploration plots...")
    
    # 1. Target Distribution
    visualizations.plot_target_distribution(
        df_clean, 'Diabetes_binary', 'plots/target_distribution.png')
    
    # 2. Histograms 
    # We select continuous or ordinal variables suitable for histograms
    hist_columns = ['BMI', 'Age', 'GenHlth', 'MentHlth', 'PhysHlth']
    visualizations.plot_feature_histograms(
        df_clean, hist_columns, 'plots/feature_histograms.png')
    
    # 3. Heatmap
    visualizations.plot_correlation_heatmap(
        df_clean, 'plots/correlation_heatmap.png')
    
    # 4. Scatter Plots
    # We explore the relationship between General Health (x) and BMI/Age (y), colored by Diabetes status
    scatter_y_cols = ['BMI', 'Age']
    visualizations.plot_scatter_plots(
        df_clean, x_col='GenHlth', y_col_list=scatter_y_cols, 
        target_col='Diabetes_binary', output_file='plots/scatter_plots.png')
        
    print(f"\nVisualizations saved to the '{'plots/'}' folder.")

    # --- Section 3: Data Partitioning & Scaling ---
    print("\n--- Partitioning and Scaling Data ---")

    # 1. Separate features (X) and target (y)
    X = df_clean.drop('Diabetes_binary', axis=1)
    y = df_clean['Diabetes_binary'].values
    
    # 2. Split Data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(10/30), random_state=42, stratify=y_temp
    )

    # Reshape y to (m, 1)
    y_train = y_train.reshape(-1, 1)
    y_val = y_val.reshape(-1, 1)
    y_test = y_test.reshape(-1, 1)

    # 3. Scale Data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # --- Section 3: Model Implementation and Training ---
    
    # 1. Initialize the network
    N_features = X_train.shape[1]
    num_unique_classes = len(np.unique(y))
    print(f"   > Detected {num_unique_classes} unique classes in target.")
    
    # LOGIC CHANGE: If binary, we use 1 output neuron (Sigmoid).
    # If multi-class, we use N neurons (Softmax).
    if num_unique_classes == 2:
        output_neurons = 1
        print("   > Configuration: Binary Classification (1 Output Neuron, Sigmoid Activation)")
    else:
        output_neurons = num_unique_classes
        print(f"   > Configuration: Multi-class Classification ({output_neurons} Output Neurons, Softmax Activation)")
    
    nn = NeuralNetwork(input_size=N_features, hidden_size=10, output_size=output_neurons)

    # 2. Train the network
    history = nn.train(
        X_train, y_train, 
        X_val, y_val, 
        epochs=EPOCHS, 
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE
    )

    # --- Section 3: Reporting & Visualization ---
    visualizations.plot_training_history(history, 'plots/training_history.png')

    # --- Section 3: Final Testing ---
    print("\n--- Final Model Evaluation on Test Set ---")
    
    error_vector, test_loss = test_TestSet_Random1((X_test, y_test), nn.params)
    
    test_preds, _ = nn.forward_pass(X_test)
    test_accuracy = calculate_accuracy(test_preds, y_test)
    
    print(f"   > Final Test Loss: {test_loss:.4f}")
    print(f"   > Final Test Accuracy: {test_accuracy:.2f}%")