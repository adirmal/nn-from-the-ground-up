import numpy as np
from .activations import activate, activation_derivative

""" 
n- number of input features
d - number of neurons in the layer
m - number of samples
activation - activation function to be used in the layer
"""
class DenseLayer:

    def __init__(self, in_dim, out_dim, activation="tanh"):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.activation = activation
        
    def init_params(self, rng):

        # Initialize weights with small random values
        W = rng.normal(
            loc=0, #expected value
            scale=0.1, #sd
            size=(self.out_dim, self.in_dim)
        )

        # Initialize biases to zero
        b = np.zeros((self.out_dim, 1))

        return {"W": W, "b": b}
    
    
    def forward(self, X, params):

        W = params["W"]
        b = params["b"]

        Z = W @ X + b

        H = activate(Z, self.activation)

        cache = (X, Z, H) #we save the values we calcualted in a temporary variable called cache so we can use them in the backward pass

        return H, cache
    
    
    
    def backward(self, U, cache, params):

        # Retrieve values from the forward pass
        X, Z, H = cache
        W = params["W"]

        # Propagate through the activation function
        delta = U * activation_derivative(
            Z, H, self.activation
        )

        # Gradient with respect to the weights
        dW = delta @ X.T

        # Gradient with respect to the biases
        db = np.sum(delta, axis=1, keepdims=True)

        # Gradient with respect to the input
        dX = W.T @ delta

        return dX, {"W": dW, "b": db}
    
    
   