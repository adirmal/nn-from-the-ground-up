import numpy as np
from src.nn.head import SoftmaxHead
from src.softmax import softmax_loss_and_gradient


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
    

def test_extreme_logits():

    head = SoftmaxHead(1, 3)

    H = np.array([[1.0]])

    params = {
        "W": np.array([
            [1000.0],
            [0.0],
            [-1000.0]
        ]),
        "b": np.zeros((3, 1))
    }

    Y = np.array([
        [0.0],
        [0.0],
        [1.0]
    ])

    loss, dH, grads = head.loss_and_backward(H, Y, params)

    # Verify that the loss is finite and correct
    assert np.isfinite(loss)
    assert np.isclose(loss, 2000.0)

    # Verify that all gradients are finite
    assert np.all(np.isfinite(dH))
    assert np.all(np.isfinite(grads["W"]))
    assert np.all(np.isfinite(grads["b"]))
    
def test_legacy_equivalence():

    rng = np.random.default_rng(42)

    head = SoftmaxHead(5, 3)

    H = rng.normal(size=(5, 4))
    params = head.init_params(rng)

    # Use non-zero biases for a meaningful comparison
    params["b"] = rng.normal(size=(3, 1))

    Y = np.eye(3)[:, [0, 1, 2, 0]]

    # Part II implementation
    loss, dH, grads = head.loss_and_backward(H, Y, params)

    # Convert the parameters to Part I representation
    X_old = np.vstack([H, np.ones((1, 4))])

    W_old = np.vstack([
        params["W"].T,
        params["b"].T
    ])

    # Part I implementation
    old_loss, old_grad = softmax_loss_and_gradient(
        W_old, X_old, Y
    )

    # Compare the losses
    assert np.isclose(loss, old_loss)

    # Compare the weight gradients
    assert np.allclose(grads["W"], old_grad[:-1, :].T)

    # Compare the bias gradients
    assert np.allclose(grads["b"], old_grad[-1:, :].T)

    
if __name__ == "__main__":
    test_softmax_head()
    test_extreme_logits()
    test_legacy_equivalence()

    print("All SoftmaxHead tests passed")