import numpy as np
from src.nn.layers import DenseLayer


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


if __name__ == "__main__":
    test_dense()