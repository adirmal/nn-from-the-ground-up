import numpy as np

from src.nn.layers import DenseLayer
from src.nn.verification import jacobian_transpose_test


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