import numpy as np

def one_hot_encode(y, num_classes):
    m = y.shape[0]
    one_hot = np.zeros((m, num_classes))
    for i in range(m):
        one_hot[i, int(y[i])] = 1
    return one_hot

def error_Random1(Y_pred, Y_true):
    """
    Computes Error based on output shape.
    - If 1 output neuron: Binary Cross Entropy
    - If >1 output neurons: Categorical Cross Entropy
    """
    m = Y_true.shape[0]
    epsilon = 1e-9
    Y_pred_clipped = np.clip(Y_pred, epsilon, 1 - epsilon)
    
    # Check if Binary (1 neuron) or Multi-class
        # --- Binary Cross Entropy ---
        # Loss = - [y * log(p) + (1-y) * log(1-p)]
        # Y_true is 0 or 1. Y_pred is probability of class 1.
        
        # Ensure Y_true is same shape (m, 1)
    Y_true = Y_true.reshape(-1, 1)
    
    log_loss_vector = -(Y_true * np.log(Y_pred_clipped) + (1 - Y_true) * np.log(1 - Y_pred_clipped))
    aggregated_error = np.sum(log_loss_vector) / m
    
    return log_loss_vector, aggregated_error
        

def calculate_accuracy(Y_pred, Y_true):
    """
    Computes accuracy handling both binary (threshold) and multi-class (argmax).
    """
    Y_true = Y_true.reshape(-1, 1)
    predicted_classes = (Y_pred > 0.5).astype(int)
    
    correct_predictions = np.sum(predicted_classes == Y_true)
    accuracy = (correct_predictions / Y_true.shape[0]) * 100
    return accuracy