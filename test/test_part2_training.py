import numpy as np
from src.nn.network import NeuralNetwork
from src.nn.layers import DenseLayer, ResidualBlock
from src.nn.head import SoftmaxHead
from src.optimization import stochastic_grad_descent, adam_sgd


def test_network_training(network, name, seed=42):

    rng = np.random.default_rng(42)

    n = 2
    m = 200
    k = 2

    # Generate input data
    X = rng.standard_normal((n, m))

    # Generate labels according to the decision boundary
    labels = (X[0, :] + X[1, :] > 0).astype(int)

    # Convert labels to one-hot encoding
    Y = np.eye(k)[labels].T

    # Create the network
    layers = [
        DenseLayer(2,5,"tanh"),      # Dense: 2 -> 5
        DenseLayer(5,5,"tanh")  # Dense: 5 -> 5
    ]

    head = SoftmaxHead(5,2)  # Softmax: 5 -> 2

    network = NeuralNetwork(layers, head)
   
    def objective(theta, X, Y):
        return network.loss_and_grad(X, Y, theta)

    # Initialize parameters
    theta = network.init_params(rng)
    

    # Calculate the initial loss
    initial_loss, _ = objective(theta, X, Y)

    # Calculate the initial accuracy
    initial_predictions = network.predict(X, theta)
    initial_accuracy =  np.mean(initial_predictions == labels)

    print("Initial loss:", initial_loss)
    print("Initial accuracy:", initial_accuracy)
    
    # Training hyperparameters
    lr = 0.1
    batch_size = 20
    epochs = 100
    
    theta_trained, history = stochastic_grad_descent(
    W=theta,
    X=X,
    C=Y,
    grad_func=objective,
    epochs=epochs,
    learning_rate=lr,
    batch_size=batch_size,
    )
    
    # Evaluate the trained network
    final_loss, _ = objective(theta_trained, X, Y)

    final_predictions = network.predict(X, theta_trained)

    final_accuracy = np.mean(final_predictions == labels)

    print("Initial loss:", initial_loss)
    print("Final loss:", final_loss)

    print("Initial accuracy:", initial_accuracy)
    print("Final accuracy:", final_accuracy)


    assert theta_trained.shape == theta.shape
    assert np.all(np.isfinite(theta_trained))
    assert np.isfinite(final_loss)
    assert final_loss < initial_loss
    assert final_accuracy > initial_accuracy
    assert final_loss < initial_loss
    assert final_accuracy > initial_accuracy
    
    
    # Train the network using Adam
    theta_adam, history_adam = adam_sgd(
        W=theta,
        X=X,
        C=Y,
        grad_func=objective,
        epochs=epochs,
        learning_rate=0.01,
        batch_size=batch_size
    )
    
    # Evaluate Adam results
    adam_loss, _ = objective(theta_adam, X, Y)

    adam_predictions = network.predict(X, theta_adam)

    adam_accuracy = np.mean(adam_predictions == labels)

    print("Adam final loss:", adam_loss)
    print("Adam final accuracy:", adam_accuracy)

    assert adam_loss < initial_loss
    assert adam_accuracy > initial_accuracy
    
if __name__ == "__main__":

    # Standard network
    standard_layers = [
        DenseLayer(2, 5, "tanh"),
        DenseLayer(5, 5, "tanh")
    ]

    standard_head = SoftmaxHead(5, 2)

    standard_network = NeuralNetwork(
        standard_layers, standard_head
    )

    # Residual network
    residual_layers = [
        DenseLayer(2, 5, "tanh"),
        ResidualBlock(5, 4, "tanh")
    ]

    residual_head = SoftmaxHead(5, 2)

    residual_network = NeuralNetwork(
        residual_layers, residual_head
    )

    # Run training tests
    test_network_training(standard_network, "Standard")
    test_network_training(residual_network, "Residual")