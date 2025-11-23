import numpy as np
from src.activations import sigmoid, relu, softmax, relu_derivative  # Update imports
from src.metrics import one_hot_encode,error_Random1,calculate_accuracy  # Import the helper we just made

class NeuralNetwork:
    """
    Implements a [N, 10, 1] neural network from scratch.
    """
    
    def __init__(self, input_size, hidden_size=10, output_size=1):
        """
        Initializes the network parameters (weights and biases).
        
        N (input_size): Number of features (13 for your dataset)
        hidden_size: 10 (as required by the project)
        output_size: 1 (as required by the project)
        """
        print(f"Initializing Neural Network with architecture: [{input_size}, {hidden_size}, {output_size}]")
        
        # We'll store parameters in a dictionary
        self.params = {}
        
        # Initialize weights with small random numbers to break symmetry
        # Initialize biases to zero
        # np.random.randn(...) * 0.01 is a common practice
        
        # Layer 1 (Hidden)
        # He Initialization: Multiply by sqrt(2 / input_size)
        self.params['W1'] = np.random.randn(input_size, hidden_size) * np.sqrt(2. / input_size)
        self.params['b1'] = np.zeros((1, hidden_size))
        
        # Layer 2 (Output)
        # Xavier Initialization: Multiply by sqrt(1 / hidden_size)
        self.params['W2'] = np.random.randn(hidden_size, output_size) * np.sqrt(1. / hidden_size)
        self.params['b2'] = np.zeros((1, output_size))
        
        self.input_size = input_size

    def forward_pass(self, X):
        """
        Implements the forward pass subroutine required by the project.
        X: Input data (batch_size, num_features)
        
        Returns:
        A2: The final output (prediction)
        cache: A dictionary storing all intermediate values (Z1, A1, Z2, A2)
               needed for backpropagation.
        """
        
        # Retrieve parameters
        W1, b1 = self.params['W1'], self.params['b1']
        W2, b2 = self.params['W2'], self.params['b2']
        
        # --- Layer 1 (Hidden Layer) ---
        # Linear step
        Z1 = np.dot(X, W1) + b1
        # Activation step (ReLU)
        A1 = relu(Z1)
        
        # --- Layer 2 (Output Layer) ---
        # Linear step
        Z2 = np.dot(A1, W2) + b2
        # Activation step (Sigmoid)
        A2 = softmax(Z2)
        
        # Store values in cache for backpropagation
        cache = {
            "Z1": Z1,
            "A1": A1,
            "Z2": Z2,
            "A2": A2
        }
        
        return A2, cache
    
    def backward_pass(self, X, Y, cache):
        W1, W2 = self.params['W1'], self.params['W2']
        A1, A2 = cache['A1'], cache['A2']
        Z1, Z2 = cache['Z1'], cache['Z2']
        m = X.shape[0]
        self.grads = {}
        
        # --- Convert Y to One-Hot for Gradient Calculation ---
        # We need Y to match the shape of A2 (batch_size, 4)
        num_classes = A2.shape[1]
        Y_one_hot = one_hot_encode(Y, num_classes)

        # --- Layer 2 Gradients ---
        # The gradient for Softmax + Categorical Cross Entropy is simply (Pred - True)
        dZ2 = A2 - Y_one_hot 
        
        self.grads['dW2'] = (1/m) * np.dot(A1.T, dZ2)
        self.grads['db2'] = (1/m) * np.sum(dZ2, axis=0, keepdims=True)
        
        # ... (Layer 1 calculation is EXACTLY the same as before) ...
        dA1 = np.dot(dZ2, W2.T)
        dZ1 = relu_derivative(dA1, Z1)
        self.grads['dW1'] = (1/m) * np.dot(X.T, dZ1)
        self.grads['db1'] = (1/m) * np.sum(dZ1, axis=0, keepdims=True)

    def update_parameters(self, learning_rate):
        """
        Updates the network's weights and biases using gradient descent.
        This is the second part of the backward pass subroutine.
        """
        
        # Retrieve parameters and gradients
        W1, b1 = self.params['W1'], self.params['b1']
        W2, b2 = self.params['W2'], self.params['b2']
        
        dW1, db1 = self.grads['dW1'], self.grads['db1']
        dW2, db2 = self.grads['dW2'], self.grads['db2']
        
        # Update rule for gradient descent
        self.params['W1'] = W1 - learning_rate * dW1
        self.params['b1'] = b1 - learning_rate * db1
        self.params['W2'] = W2 - learning_rate * dW2
        self.params['b2'] = b2 - learning_rate * db2

    def test_ValidationSet_Random1(self, X_set, Y_set):
        """
        Evaluates the network's performance on a given dataset (e.g., validation or test).
        This single function fulfills the requirements for both the
        "Validation Function" and "Testing Function" by returning
        the error vector and aggregated error.
        
        X_set: The input features for the validation/test set.
        Y_set: The true labels for the validation/test set.
        
        Returns:
        error_vector: The sample-wise BCE loss.
        agg_error: The aggregated loss (mean BCE).
        """
        
        # 1. Perform a forward pass to get predictions
        # We don't need the cache here since we're not backpropagating
        predictions, _ = self.forward_pass(X_set)
        
        # 2. Compute the error vector and aggregated error
        error_vector, agg_error = error_Random1(predictions, Y_set)
        
        # 3. Return the values as required by the PDF
        return error_vector, agg_error
    
    
    def train(self, X_train, y_train, X_val, y_val, epochs, learning_rate, batch_size=100):
        """
        Implements the main training loop as required by the project.
        - Loops for 'epochs'
        - Divides training data into 'batches'
        - Performs forward/backward pass for each batch
        - Validates the model after each epoch
        
        Returns:
        A history dictionary containing lists of metrics for plotting.
        """
        print(f"--- Starting Training ---")
        print(f"Epochs: {epochs}, Learning Rate: {learning_rate}, Batch Size: {batch_size}")
        
        # history will store our metrics for plotting
        history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
        
        num_samples = X_train.shape[0]
        
        # --- Epoch Loop ---
        for epoch in range(1, epochs + 1):
            
            # --- Shuffle training data ---
            # This is crucial for mini-batch gradient descent
            permutation = np.random.permutation(num_samples)
            X_train_shuffled = X_train[permutation]
            y_train_shuffled = y_train[permutation]
            
            # --- Batching Loop ---
            # As required, batch size is 100
            for i in range(0, num_samples, batch_size):
                # Get the mini-batch
                X_batch = X_train_shuffled[i : i + batch_size]
                y_batch = y_train_shuffled[i : i + batch_size]
                
                # --- Training Procedure for the batch ---
                # 1. Forward Pass
                predictions, cache = self.forward_pass(X_batch)
                
                # 2. Backward Pass (Compute Gradients)
                self.backward_pass(X_batch, y_batch, cache)
                
                # 3. Update Parameters
                self.update_parameters(learning_rate)

            # --- End of Epoch: Validation and Reporting ---
            
            # 1. Get metrics for the FULL training set
            train_preds, _ = self.forward_pass(X_train)
            _, train_loss = self.test_ValidationSet_Random1(X_train, y_train)
            train_acc = calculate_accuracy(train_preds, y_train)
            
            # 2. Get metrics for the validation set
            val_preds, _ = self.forward_pass(X_val)
            _, val_loss = self.test_ValidationSet_Random1(X_val, y_val)
            val_acc = calculate_accuracy(val_preds, y_val)
            
            # 3. Store metrics in history
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)
            
            # 4. Print epoch results (for tabular reporting)
            print(f"Epoch {epoch:02}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        print("--- Training Complete ---")
        return history
    
def test_TestSet_Random1(labeled_input_matrix, weights_matrix):
        """
        Evaluates the trained network on the independent test set.
        Executes a forward pass using the provided weights and computes the error.
        
        Args:
            labeled_input_matrix: A tuple containing (X_test, y_test).
            weights_matrix: A dictionary containing 'W1', 'b1', 'W2', 'b2'.
            
        Returns:
            Error_Vector: The individual error for each sample.
            Error: The single aggregated error metric.
        """
        # 1. Unpack the inputs
        X_input, Y_target = labeled_input_matrix
        
        # 2. Unpack the weights
        W1, b1 = weights_matrix['W1'], weights_matrix['b1']
        W2, b2 = weights_matrix['W2'], weights_matrix['b2']
        
        # 3. Perform Forward Pass (using the passed weights)
        # Layer 1
        Z1 = np.dot(X_input, W1) + b1
        A1 = relu(Z1)
        
        # Layer 2
        Z2 = np.dot(A1, W2) + b2
        
        # Detect if Binary (1 output) or Multi-class (>1 output) to choose activation
        if W2.shape[1] == 1:
            A2 = sigmoid(Z2)
        else:
            A2 = softmax(Z2)
            
        # 4. Compute Error
        # We use the error_calculation function from metrics.py
        Error_Vector, Error = error_Random1(A2, Y_target)
        
        return Error_Vector, Error