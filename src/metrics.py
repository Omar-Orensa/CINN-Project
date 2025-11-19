import numpy as np

def one_hot_encode(y, num_classes):
    """Helper to convert integer labels (0, 1, 2) to one-hot vectors."""
    m = y.shape[0]
    one_hot = np.zeros((m, num_classes))
    for i in range(m):
        one_hot[i, int(y[i])] = 1
    return one_hot

def error_calculation(Y_pred, Y_true):
    """
    Computes Categorical Cross-Entropy Loss.
    Y_pred: Softmax probabilities (batch_size, 4)
    Y_true: Integer labels (batch_size, 1) -> e.g., [0, 2, 1, ...]
    """
    m = Y_true.shape[0]
    epsilon = 1e-9
    Y_pred_clipped = np.clip(Y_pred, epsilon, 1 - epsilon)
    
    # For each sample, pick the probability corresponding to the true class
    # This is effectively: log(probability_of_correct_class)
    correct_logprobs = -np.log(Y_pred_clipped[range(m), Y_true.flatten().astype(int)])
    
    aggregated_error = np.sum(correct_logprobs) / m
    
    # Return the vector of errors and the mean
    return correct_logprobs, aggregated_error

def calculate_accuracy(Y_pred, Y_true):
    """
    Computes accuracy for multi-class.
    """
    # Get the class with the highest probability (argmax)
    predicted_classes = np.argmax(Y_pred, axis=1)
    
    # Compare with true labels (flatten Y_true to match shape)
    correct_predictions = np.sum(predicted_classes == Y_true.flatten())
    
    accuracy = (correct_predictions / Y_true.shape[0]) * 100
    return accuracy