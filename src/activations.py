import numpy as np

def sigmoid(Z):
    """
    Computes the Sigmoid activation function.
    Z: numpy array of any shape
    Returns A (activation) and cache (Z)
    """
    A = 1 / (1 + np.exp(-Z))
    return A

def sigmoid_derivative(dA, Z):
    """
    Computes the derivative of the Sigmoid function.
    dA: Gradient of the cost with respect to the activation A
    Z: The input to the activation function (cached from forward pass)
    """
    s = 1 / (1 + np.exp(-Z))
    dZ = dA * s * (1 - s)
    return dZ

def relu(Z):
    """
    Computes the ReLU activation function.
    Z: numpy array of any shape
    Returns A (activation) and cache (Z)
    """
    A = np.maximum(0, Z)
    return A

def relu_derivative(dA, Z):
    """
    Computes the derivative of the ReLU function.
    dA: Gradient of the cost with respect to the activation A
    Z: The input to the activation function (cached from forward pass)
    """
    dZ = np.array(dA, copy=True)
    # When Z <= 0, the gradient is 0
    dZ[Z <= 0] = 0
    return dZ