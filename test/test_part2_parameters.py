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
    
if __name__ == "__main__":
    test_parameter_layout()
    print("Parameter layout tests passed")