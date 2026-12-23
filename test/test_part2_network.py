import numpy as np
import src.nn.verification as verification
from src.nn.network import NeuralNetwork
from src.nn.layers import DenseLayer, ResidualBlock
from src.nn.head import SoftmaxHead


def test_network_gradient(network,name, seed=42):

    rng = np.random.default_rng(seed)

    # Number of input features
    n = 2

    # Number of samples
    m = 10

    # Number of classes
    k = 3

    # Generate random input data
    X = rng.standard_normal((n, m))

    # Generate random class labels
    labels = rng.integers(0, k, size=m)

    # Convert labels to one-hot encoding
    Y = np.eye(k)[labels].T

    # Initialize all network parameters
    theta = network.init_params(rng)

    #  Define the objective function
    def f(theta):
        loss,_ = network.loss_and_grad(X, Y, theta)
        return loss

    #  Define the gradient function
    def grad(theta):
        _, grads = network.loss_and_grad(X, Y, theta)
        return grads
    
    
    G = grad(theta)

    assert G.shape == theta.shape
    assert np.all(np.isfinite(G))
    assert np.isfinite(f(theta))
    verification.gradient_test(f, theta, G, rng, name)
    
    
if __name__ == "__main__":

        # Standard neural network
        standard_layers = [
            DenseLayer(2, 5, "tanh"),
            DenseLayer(5, 5, "tanh"),
        ]

        standard_head = SoftmaxHead(5, 3)

        standard_network = NeuralNetwork(
            standard_layers,
            standard_head
        )

        # Residual neural network
        residual_layers = [
            DenseLayer(2, 5, "tanh"),
            ResidualBlock(5, 4),
        ]

        residual_head = SoftmaxHead(5, 3)

        residual_network = NeuralNetwork(
            residual_layers,
            residual_head
        )

        # Run gradient tests
        test_network_gradient(
            standard_network,
            "standard_network"
        )

        test_network_gradient(
            residual_network,
            "residual_network"
        )