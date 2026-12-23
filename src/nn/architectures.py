from src.nn.layers import DenseLayer, ResidualBlock
from src.nn.head import SoftmaxHead
from src.nn.network import NeuralNetwork


def build_standard_network(
    input_dim,
    hidden_dim,
    num_classes,
    depth,
    activation="tanh"
):
    layers = []

    # Create the first hidden layer
    layers.append(DenseLayer(input_dim, hidden_dim, activation=activation))

    # Create the remaining hidden layers
    for _ in range(depth - 1):
        layers.append(DenseLayer(hidden_dim, hidden_dim, activation=activation))

    # Create the classification head
    head = SoftmaxHead(hidden_dim, num_classes)

    # Return the complete network
        
    return NeuralNetwork(layers, head)


def build_residual_network(
    input_dim,
    hidden_dim,
    residual_dim,
    num_classes,
    depth,
    activation="tanh"
):
    if depth < 1:
        raise ValueError("Depth must be at least 1")

    layers = []

    # Create the initial Dense layer
    layers.append(DenseLayer(input_dim, hidden_dim, activation=activation))

    # Create the residual blocks
    for _ in range(depth - 1):
        layers.append(ResidualBlock(hidden_dim, residual_dim, activation=activation)
        )

    #  Create the classification head
    head = SoftmaxHead(hidden_dim, num_classes)

    #  Return the complete network
    return NeuralNetwork(layers, head)