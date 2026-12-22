import numpy as np
from src.nn.head import SoftmaxHead


def test_softmax_head():

    head = SoftmaxHead(5, 3)

    rng = np.random.default_rng(42)

    H = rng.normal(size=(5, 4))

    params = {
        "W": np.zeros((3, 5)),
        "b": np.zeros((3, 1))
    }

    Y = np.array([
        [1, 0, 0, 1],
        [0, 1, 0, 0],
        [0, 0, 1, 0]
    ])

    # Your implementation
    P = head.probabilities(H, params)
    assert P.shape == (3, 4), f"Expected shape (3, 4), but got {P.shape}"
    assert np.allclose(np.sum(P, axis=0), 1), "Probabilities do not sum to 1"
    assert np.allclose(P,1/3), "Probabilities are not uniform when weights and biases are zero"
    loss, dH, dic = head.loss_and_backward(H, Y, params)
    assert loss == np.log(3), f"Expected loss {np.log(3)}, but got {loss}"
    assert dH.shape == H.shape, f"Expected dH shape {H.shape}, but got {dH.shape}"
    assert dic["W"].shape == params["W"].shape, f"Expected dW shape {params['W'].shape}, but got {dic['W'].shape}"
    assert dic["b"].shape == params["b"].shape, f"Expected db shape {params['b'].shape}, but got {dic['b'].shape}"
    
    
if __name__ == "__main__":
    test_softmax_head()
    print("Softmax head test passed")
