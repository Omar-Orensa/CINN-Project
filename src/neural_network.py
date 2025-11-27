import numpy as np
from src.activations import sigmoid, relu, softmax, relu_derivative
from src.metrics import one_hot_encode, error_Random1, calculate_accuracy

class NeuralNetwork:
    def __init__(self, input_size, hidden_size=10, output_size=1):
        print(f"Initializing Neural Network: [{input_size} -> {hidden_size} -> {output_size}]")
        self.params = {}
        self.params['W1'] = np.random.randn(input_size, hidden_size) * np.sqrt(2. / input_size)
        self.params['b1'] = np.zeros((1, hidden_size))
        self.params['W2'] = np.random.randn(hidden_size, output_size) * np.sqrt(1. / hidden_size)
        self.params['b2'] = np.zeros((1, output_size))
        self.input_size = input_size

    def forward_pass(self, X):
        W1, b1 = self.params['W1'], self.params['b1']
        W2, b2 = self.params['W2'], self.params['b2']
        
        # Layer 1
        Z1 = np.dot(X, W1) + b1
        A1 = relu(Z1)
        
        # Layer 2
        Z2 = np.dot(A1, W2) + b2
        
        # LOGIC CHANGE: Select activation based on output dimensions
        A2 = sigmoid(Z2) # Binary: Sigmoid
        
        cache = {"Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2}
        return A2, cache
    
    def backward_pass(self, X, Y, cache):
        W1, W2 = self.params['W1'], self.params['W2']
        A1, A2 = cache['A1'], cache['A2']
        Z1 = cache['Z1']
        m = X.shape[0]
        self.grads = {}
        dZ2 = A2 - Y  
        
        self.grads['dW2'] = (1/m) * np.dot(A1.T, dZ2)
        self.grads['db2'] = (1/m) * np.sum(dZ2, axis=0, keepdims=True)
        
        # --- Layer 1 Gradients ---
        dA1 = np.dot(dZ2, W2.T)
        dZ1 = relu_derivative(dA1, Z1)
        self.grads['dW1'] = (1/m) * np.dot(X.T, dZ1)
        self.grads['db1'] = (1/m) * np.sum(dZ1, axis=0, keepdims=True)

    def update_parameters(self, learning_rate):
        W1, b1 = self.params['W1'], self.params['b1']
        W2, b2 = self.params['W2'], self.params['b2']
        dW1, db1 = self.grads['dW1'], self.grads['db1']
        dW2, db2 = self.grads['dW2'], self.grads['db2']
        
        self.params['W1'] = W1 - learning_rate * dW1
        self.params['b1'] = b1 - learning_rate * db1
        self.params['W2'] = W2 - learning_rate * dW2
        self.params['b2'] = b2 - learning_rate * db2

    def test_ValidationSet_Random1(self, X_set, Y_set):
        predictions, _ = self.forward_pass(X_set)
        error_vector, agg_error = error_Random1(predictions, Y_set)
        return error_vector, agg_error
    
    def train(self, X_train, y_train, X_val, y_val, epochs, learning_rate, batch_size=100):
        print(f"--- Starting Training ---")
        history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
        num_samples = X_train.shape[0]
        
        for epoch in range(1, epochs + 1):
            permutation = np.random.permutation(num_samples)
            X_train_shuffled = X_train[permutation]
            y_train_shuffled = y_train[permutation]
            
            for i in range(0, num_samples, batch_size):
                X_batch = X_train_shuffled[i : i + batch_size]
                y_batch = y_train_shuffled[i : i + batch_size]
                predictions, cache = self.forward_pass(X_batch)
                self.backward_pass(X_batch, y_batch, cache)
                self.update_parameters(learning_rate)

            _, train_loss = self.test_ValidationSet_Random1(X_train, y_train)
            train_preds, _ = self.forward_pass(X_train)
            train_acc = calculate_accuracy(train_preds, y_train)
            
            _, val_loss = self.test_ValidationSet_Random1(X_val, y_val)
            val_preds, _ = self.forward_pass(X_val)
            val_acc = calculate_accuracy(val_preds, y_val)
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)
            
            print(f"Epoch {epoch:02}/{epochs} | Loss: {train_loss:.4f} | Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        return history

def test_TestSet_Random1(labeled_input_matrix, weights_matrix):
        X_input, Y_target = labeled_input_matrix
        W1, b1 = weights_matrix['W1'], weights_matrix['b1']
        W2, b2 = weights_matrix['W2'], weights_matrix['b2']
        
        Z1 = np.dot(X_input, W1) + b1
        A1 = relu(Z1)
        Z2 = np.dot(A1, W2) + b2
        
        # LOGIC CHANGE: External testing function must also switch activations
        A2 = sigmoid(Z2)
            
        Error_Vector, Error = error_Random1(A2, Y_target)
        return Error_Vector, Error