import numpy as np

from src.data import load_dataset
from src.tracker import make_tracker
from src.optimization import stochastic_grad_descent, adam_sgd
from src.nn.network import NeuralNetwork
from src.nn.layers import DenseLayer, ResidualBlock
from src.nn.head import SoftmaxHead


def train_network():

    rng = np.random.default_rng(42)

    # Load dataset
    Xt, Ct, Xv, Cv = load_dataset(
        "SwissRollData", add_bias=False
    )

    # Dataset dimensions
    n = Xt.shape[0]
    k = Ct.shape[0]

    # Define hidden width
    width = 10

    # Build the network
    layers = [
        DenseLayer(2,10), #  Input -> hidden
        DenseLayer(10,10)   # Hidden -> hidden
    ]

    head = SoftmaxHead(10,2)  # Hidden -> Output

    network = NeuralNetwork(layers, head)

    # Initialize parameters
    theta = network.init_params(rng)
    
    def objective(theta, X, C):
        return network.loss_and_grad(X, C, theta)
    
    def network_loss(theta, X, C):
        loss, _ = objective(theta, X, C)
        return loss
    
    def network_accuracy(theta, X, C):

        # Predict the class of each sample
        predictions = network.predict(X, theta)

        # Extract the true labels
        labels = np.argmax(C, axis=0)

        # Calculate accuracy
        return np.mean(predictions == labels)
    
    callback, history = make_tracker(
        Xt, Ct, Xv, Cv,
        sample=1000,
        patience=500,
        loss_func=network_loss,
        accuracy_func=network_accuracy
    )
    
    theta_trained, optimizer_history = stochastic_grad_descent(
    W=theta.copy(),
    X=Xt,
    C=Ct,
    grad_func=objective,
    epochs=500,
    learning_rate=0.1,
    batch_size=64,
    callback=callback,
    stopping_threshold=0.0,
    )
    print("Epochs completed:", len(history["train_loss"]))

    print("Final training loss:", history["train_loss"][-1])
    print("Final validation loss:", history["val_loss"][-1])

    print("Final training accuracy:", history["train_acc"][-1])
    print("Final validation accuracy:", history["val_acc"][-1])

    print("Input dimension:", n)
    print("Number of classes:", k)
    print("Number of parameters:", theta.size)
    
    print("Training loss history:", history["train_loss"])
    print("Validation loss history:", history["val_loss"])

    print("Training accuracy history:", history["train_acc"])
    print("Validation accuracy history:", history["val_acc"])
    
    predictions = network.predict(Xv, theta_trained)

    print("Predicted class distribution:",
        np.bincount(predictions, minlength=k))

    print("True class distribution:",
        np.bincount(np.argmax(Cv, axis=0), minlength=k))


if __name__ == "__main__":
    train_network()