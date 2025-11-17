import numpy as np

def error_calculation(Y_pred, Y_true):
    """
    Computes the Binary Cross-Entropy (BCE) loss.
    This fulfills the 'Error Calculation Function' requirement.
    
    Y_pred (A2): The sigmoid predictions from the output layer.
    Y_true (Y): The true labels (0 or 1).
    """
    
    # Get the number of samples
    m = Y_true.shape[0]
    
    # --- Epsilon trick to prevent log(0) ---
    # We must "clip" the predictions to avoid values of exactly 0 or 1,
    # which would cause np.log(0) = -infinity.
    epsilon = 1e-9
    Y_pred_clipped = np.clip(Y_pred, epsilon, 1 - epsilon)
    
    # 1. Error Vector (Sample-wise BCE Loss)
    # This is the formula: - (y*log(p) + (1-y)*log(1-p))
    error_vector = - (Y_true * np.log(Y_pred_clipped) + 
                      (1 - Y_true) * np.log(1 - Y_pred_clipped))
    
    # 2. Aggregated Error (Mean BCE Loss)
    # This is the average loss over the whole batch
    aggregated_error = (1 / m) * np.sum(error_vector)
    
    return error_vector, aggregated_error

def calculate_accuracy(Y_pred, Y_true):
    """
    Computes the classification accuracy.
    This fulfills the 'Accuracy Evaluation Function' requirement.
    
    Y_pred (A2): The sigmoid predictions (probabilities) from the output layer.
    Y_true (Y): The true labels (0 or 1).
    """
    
    # Convert probabilities to binary class predictions
    # A prediction > 0.5 is class 1, otherwise class 0
    Y_pred_labels = (Y_pred > 0.5).astype(int)
    
    # Compare predictions to true labels
    correct_predictions = np.sum(Y_pred_labels == Y_true)
    
    # Calculate accuracy as a percentage
    accuracy = (correct_predictions / Y_true.shape[0]) * 100
    
    return accuracy