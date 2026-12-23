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
        
    def init_params(self, rng, scale=0.1):

        # Initialize weights with small random values
        W = rng.normal(
            loc=0, #expected value
            scale=scale, #sd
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
    
    def parameter_specs(self):
        return [
            ("W", (self.out_dim, self.in_dim)),
            ("b", (self.out_dim, 1))
        ]
    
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
    
class ResidualBlock:
    
        def parameter_specs(self):
            return [
                ("W1", (self.inner_width, self.width)),
                ("b1", (self.inner_width, 1)),
                ("W2", (self.width, self.inner_width))
            ]
            
        #width is n, inner_width is d
        def __init__(self, width, inner_width, activation="tanh"):
            self.width = width
            self.inner_width = inner_width
            self.activation = activation

        def init_params(self, rng, scale=0.1):
            # Initialize weights and biases for the first dense layer
            W1 = rng.normal(loc=0, scale=scale, size=(self.inner_width, self.width))
            b1 = np.zeros((self.inner_width, 1))

            # Initialize weights and biases for the second dense layer
            W2 = rng.normal(loc=0, scale=scale, size=(self.width, self.inner_width))

            return {"W1": W1, "b1": b1, "W2": W2}

        def forward(self, X, params):

            # Retrieve the parameters
            W1 = params["W1"]
            b1 = params["b1"]
            W2 = params["W2"]

            # Calculate the affine transformation
            Z = W1 @ X + b1

            # Apply the activation function
            A = activate(Z, self.activation)

            # Calculate the output with the skip connection
            H = X + W2 @ A

            # Save values needed for backward
            cache = (X, Z, A)

            return H, cache

        def backward(self, U, cache, params):

            # Retrieve cached values
            X, Z, A = cache

            # Retrieve the weights
            W1 = params["W1"]
            W2 = params["W2"]
            # Calculate the gradient with respect to W2
            dW2 = U @ A.T
            # Propagate the gradient to A
            dA = W2.T @ U
            # Propagate through the activation function
            delta = dA * activation_derivative(Z, A, self.activation)
            # Calculate the gradient with respect to W1
            dW1 = delta @ X.T
            # Calculate the gradient with respect to b1
            db1 = np.sum(delta, axis=1, keepdims=True)
            # Calculate the input gradient (including the skip connection)
            dX = U + W1.T @ delta
            return dX, {"W1": dW1, "b1": db1, "W2": dW2}
        
