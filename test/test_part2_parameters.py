import numpy as np
from src.nn.parameters import ParameterLayout


def test_parameter_layout():

    specs = [
        ("W1", (3, 2)),
        ("b1", (3, 1)),
        ("W2", (2, 3))
    ]

    layout = ParameterLayout(specs)

    params = {
        "W1": np.array([[1, 2], [3, 4], [5, 6]]),
        "b1": np.array([[7], [8], [9]]),
        "W2": np.array([[10, 11, 12], [13, 14, 15]])
    }

    assert layout.num_params == 3 * 2 + 3 * 1 + 2 * 3
    theta = layout.pack(params)
    assert theta.shape == (layout.num_params,)
    for i in range(layout.num_params):
        assert theta[i] == i+1
    unpacked_params = layout.unpack(theta)
    for name in params:
        assert np.allclose(unpacked_params[name], params[name])
        assert unpacked_params[name].shape == params[name].shape
    theta2 = layout.pack(unpacked_params)
    assert np.allclose(theta, theta2)
    
    
def test_duplicate_names():

    specs = [
        ("W", (2, 3)),
        ("W", (3, 4))
    ]

    try:
        ParameterLayout(specs)
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate names accepted")
    
def test_invalid_parameter_shape():

    layout = ParameterLayout([("W", (2, 3))])

    params = {
        "W": np.zeros((3, 2))
    }

    try:
        layout.pack(params)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid shape accepted")    


def test_invalid_theta_shape():

    layout = ParameterLayout([("W", (2, 3))])

    theta = np.zeros(7)

    try:
        layout.unpack(theta)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid theta shape accepted")
    
if __name__ == "__main__":
    test_parameter_layout()
    test_duplicate_names()
    test_invalid_parameter_shape()
    test_invalid_theta_shape()

    print("All parameter layout tests passed")