import numpy as np
from experiments.results import save_results, plot_experiment

from src.data import load_dataset
from src.tracker import make_tracker
from src.optimization import stochastic_grad_descent, adam_sgd
from src.nn.architectures import (
    build_standard_network,
    build_residual_network
)


def run_experiment(
    dataset="SwissRollData",
    architecture="standard",
    width=10,
    residual_dim=5,
    depth=2,
    activation="tanh",
    optimizer="sgd",
    learning_rate=0.1,
    batch_size=64,
    epochs=500,
    stopping_threshold=0.0,
    patience=500,
    scale=0.1,
    sample=1000,
    seed=42
):

    rng_init = np.random.default_rng(seed)
    rng_optimizer = np.random.default_rng(seed + 1)
    rng_tracker = np.random.default_rng(seed + 2)

    # Load dataset
    Xt, Ct, Xv, Cv = load_dataset(
        dataset, add_bias=False
    )

    # Dataset dimensions
    n = Xt.shape[0]
    k = Ct.shape[0]

    # Build the requested architecture
    if architecture == "standard":
        network = build_standard_network(
            input_dim=n,
            hidden_dim=width,
            num_classes=k,
            depth=depth,
            activation=activation
        )

    elif architecture == "residual":
        network = build_residual_network(
            input_dim=n,
            hidden_dim=width,
            residual_dim=residual_dim,
            num_classes=k,
            depth=depth,
            activation=activation
        )

    else:
        raise ValueError("Unknown architecture")

    # Initialize network parameters
    theta = network.init_params(rng_init, scale=scale)

    # Objective function for the optimizer
    def objective(theta, X, C):
        return network.loss_and_grad(X, C, theta)

    # Loss function for the tracker
    def network_loss(theta, X, C):
        loss, _ = objective(theta, X, C)
        return loss

    # Accuracy function for the tracker
    def network_accuracy(theta, X, C):
        predictions = network.predict(X, theta)
        labels = np.argmax(C, axis=0)

        return np.mean(predictions == labels)

    # Create tracker
    callback, history = make_tracker(
        Xt, Ct, Xv, Cv,
        sample=sample,
        patience=patience,
        loss_func=network_loss,
        accuracy_func=network_accuracy,
        rng=rng_tracker
    )

    # Select optimizer
    if optimizer == "sgd":
        optimizer_func = stochastic_grad_descent

    elif optimizer == "adam":
        optimizer_func = adam_sgd

    else:
        raise ValueError("Unknown optimizer")

    # Train the network
    theta_trained, optimizer_history = optimizer_func(
        W=theta.copy(),
        X=Xt,
        C=Ct,
        grad_func=objective,
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        callback=callback,
        stopping_threshold=stopping_threshold,
        rng=rng_optimizer
    )

    # Evaluate the trained network on the full datasets
    train_loss = network_loss(theta_trained, Xt, Ct)
    val_loss = network_loss(theta_trained, Xv, Cv)

    train_acc = network_accuracy(theta_trained, Xt, Ct)
    val_acc = network_accuracy(theta_trained, Xv, Cv)

    # Store experiment results
    results = {
        "dataset": dataset,
        "architecture": architecture,
        "optimizer": optimizer,
        "depth": depth,
        "width": width,
        "residual_dim": residual_dim,
        "activation": activation,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "epochs": epochs,
        "stopping_threshold": stopping_threshold,
        "patience": patience,
        "scale": scale,
        "sample": sample,
        "seed": seed,
        "num_parameters": theta.size,
        "epochs_completed": len(history["train_loss"]),
        "train_loss": train_loss,
        "val_loss": val_loss,
        "train_acc": train_acc,
        "val_acc": val_acc,
        "history": history,
        "optimizer_history": optimizer_history,
        "theta": theta_trained,
        "network": network
    }

    # Print experiment summary
    print("\n--- Experiment Results ---")
    print("Dataset:", dataset)
    print("Architecture:", architecture)
    print("Optimizer:", optimizer)
    print("Depth:", depth)
    print("Hidden width:", width)
    print("Number of parameters:", theta.size)
    print("Epochs completed:", results["epochs_completed"])
    print("Final training loss:", train_loss)
    print("Final validation loss:", val_loss)
    print("Final training accuracy:", train_acc)
    print("Final validation accuracy:", val_acc)

    return results

if __name__ == "__main__":

    results = []

    for dataset in ["SwissRollData", "GMMData"]:
        for architecture in ["standard", "residual"]:
            for optimizer in ["sgd", "adam"]:

                result = run_experiment(
                    dataset=dataset,
                    architecture=architecture,
                    optimizer=optimizer,
                    depth=2,
                    width=10,
                    residual_dim=5,
                    learning_rate=0.1 if optimizer == "sgd" else 0.01,
                    batch_size=64,
                    epochs=500,
                    stopping_threshold=0.0,
                    patience=500,
                    seed=42
                )

                results.append(result)

                plot_experiment(
                    result,
                    "figures/part2/baseline"
                )

    save_results(
        results,
        "results/part2/baseline/summary.csv"
    )
