import numpy as np

from src.nn.layers import DenseLayer, ResidualBlock
from src.nn.verification import jacobian_transpose_test

def verify_dense():
    rng = np.random.default_rng(42)

    n = 2  # Number of input features
    d = 3  # Number of neurons
    m = 4  # Number of samples

    # Use tanh as required for the Jacobian tests
    layer = DenseLayer(n, d, "tanh")

    X = rng.normal(size=(n, m))

    params = layer.init_params(rng)

    # Forward pass
    H, cache = layer.forward(X, params)

    # Generate an artificial upstream gradient
    U = rng.normal(size=H.shape)

    # Backward pass
    dX, grads = layer.backward(U, cache, params)


    def forward_X(X_new):

        H, cache = layer.forward(X_new, params)

        return H
    
    jacobian_transpose_test(
        func=forward_X,
        q=X,
        U=U,
        G=dX,
        rng=rng,
        name="Dense_X"
    )

    def forward_W(W_new):

        # Create a dictionary with the new weights
        params_new = {
            "W": W_new,
            "b": params["b"]  # Keep the original biases
        }
        H, cache = layer.forward(X, params_new)

        return H

    jacobian_transpose_test(
        func=forward_W,
        q=params["W"],
        U=U,
        G=grads["W"],
        rng=rng,
        name="Dense_W"
    )

    def forward_b(b_new):

        # Create a dictionary with the new biases
        params_new = {
            "W": params["W"],  # Keep the original weights
            "b": b_new
        }
        H, cache = layer.forward(X, params_new)

        return H

    jacobian_transpose_test(
        func=forward_b, 
        q=params["b"],
        U=U,
        G=grads["b"],
        rng=rng,
        name="Dense_b"
    )

def verify_residual():

    rng = np.random.default_rng(42)

    n = 2
    d = 3
    m = 4

    # Create a residual block with tanh activation
    residual_block = ResidualBlock(n, d, "tanh")

    # Generate random input
    X = rng.normal(size=(n, m))

    # Initialize parameters
    params = residual_block.init_params(rng)

    # Perform forward pass
    H, cache = residual_block.forward(X, params)

    # Generate an upstream gradient U
    U = rng.normal(size=H.shape)

    # Perform backward pass
    dX, grads = residual_block.backward(U, cache, params)
    
    def forward_X(X_new):
        H, cache = residual_block.forward(X_new, params)
        return H
    
    def forward_W1(W1_new):
        params_new = {
            "W1": W1_new,
            "b1": params["b1"],
            "W2": params["W2"]
        }
        H, cache = residual_block.forward(X, params_new)
        return H
    
    def forward_b1(b1_new):
        params_new = {
            "W1": params["W1"],
            "b1": b1_new,
            "W2": params["W2"]
        }
        H, cache = residual_block.forward(X, params_new)
        return H
    
    def forward_W2(W2_new):
        params_new = {
            "W1": params["W1"],
            "b1": params["b1"],
            "W2": W2_new
        }
        H, cache = residual_block.forward(X, params_new)
        return H
    
    jacobian_transpose_test(
        func=forward_X,
        q=X,
        U=U,
        G=dX,
        rng=rng,
        name="Residual_X"
    )
    
    jacobian_transpose_test(
        func=forward_W1,
        q=params["W1"],
        U=U,    
        G=grads["W1"],
        rng=rng,
        name="Residual_W1"  
    )
    
    jacobian_transpose_test(
        func=forward_b1,
        q=params["b1"],
        U=U,
        G=grads["b1"],
        rng=rng,
        name="Residual_b1"
    )
    
    jacobian_transpose_test(
        func=forward_W2,    
        q=params["W2"],
        U=U,
        G=grads["W2"],
        rng=rng,
        name="Residual_W2"
    )
    
if __name__ == "__main__":
    verify_dense()
    verify_residual()