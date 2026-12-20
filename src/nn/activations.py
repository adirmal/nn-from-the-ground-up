import numpy as np


def activate(z, kind):

    if kind == "tanh":
        return np.tanh(z)

    elif kind == "relu":
        return np.maximum(0, z)

    else:
        raise ValueError(f"Unknown activation: {kind}")


def activation_derivative(z, h, kind):

    if kind == "tanh":
        return 1 - h**2

    #create a matrix that shows which elemets are positive and then transforms it to 1 for positive and 0 for negative
    elif kind == "relu":
        return (z > 0).astype(float)

    else:
        raise ValueError(f"Unknown activation: {kind}")
    
    
if __name__ == "__main__":

    z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

    # Test ReLU
    h = activate(z, "relu")
    dh = activation_derivative(z, h, "relu")

    assert np.array_equal(h, [0, 0, 0, 1, 2])
    assert np.array_equal(dh, [0, 0, 0, 1, 1])

    # Test Tanh
    h = activate(z, "tanh")
    dh = activation_derivative(z, h, "tanh")

    assert np.isclose(h[2], 0)
    assert np.isclose(dh[2], 1)
    assert np.all(np.abs(h) < 1)
    assert np.all(dh > 0)

    print("All activation tests passed")