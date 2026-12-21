import numpy as np
from src.nn.layers import DenseLayer, ResidualBlock


def test_dense():

    layer = DenseLayer(2, 3, "relu")

    X = np.array([
        [2.0],
        [3.0]
    ])

    params = {
        "W": np.array([
            [1.0, 2.0],
            [-1.0, 1.0],
            [2.0, -1.0]
        ]),
        "b": np.array([
            [0.0],
            [1.0],
            [-2.0]
        ])
    }

    # Forward pass
    H, cache = layer.forward(X, params)

    expected_H = np.array([
        [8.0],
        [2.0],
        [0.0]
    ])

    assert np.allclose(H, expected_H)

    # Backward pass with an artificial upstream gradient
    U = np.ones_like(H)

    dX, grads = layer.backward(U, cache, params)

    expected_dW = np.array([
        [2.0, 3.0],
        [2.0, 3.0],
        [0.0, 0.0]
    ])

    expected_db = np.array([
        [1.0],
        [1.0],
        [0.0]
    ])

    expected_dX = np.array([
        [0.0],
        [3.0]
    ])

    assert np.allclose(grads["W"], expected_dW)
    assert np.allclose(grads["b"], expected_db)
    assert np.allclose(dX, expected_dX)

    print("Dense layer tests passed")
    
def test_residual_skip():

    residual_block = ResidualBlock(2, 3, "relu")

    rng = np.random.default_rng(42)

    X = rng.normal(size=(2, 4))

    params = residual_block.init_params(rng)
    params["W2"] = np.zeros_like(params["W2"])

    # Test forward pass
    H, cache = residual_block.forward(X, params)

    assert np.allclose(H, X)

    # Test backward pass
    U = rng.normal(size=H.shape)

    dX, grads = residual_block.backward(U, cache, params)

    assert np.allclose(dX, U)
    assert np.allclose(grads["W1"], 0)
    assert np.allclose(grads["b1"], 0)

    print("Residual skip connection test passed")
    


if __name__ == "__main__":
    test_dense()
    test_residual_skip()