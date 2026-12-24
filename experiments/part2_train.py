from time import perf_counter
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
    seed=42,
    track_best=False,
    full_validation=False,
    min_epochs=0,
    lr_decay=1.0,
    decay_every=50
):
    start = perf_counter()
    if epochs < 1 or patience < 1 or min_epochs < 0:
        raise ValueError("Invalid epochs, patience or min_epochs")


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
        loss, gradient = network.loss_and_grad(X, C, theta)
        if not np.isfinite(loss) or not np.isfinite(gradient).all():
            raise FloatingPointError("Non-finite loss or gradient")
        return loss, gradient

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
        rng=rng_tracker,
        track_best=track_best,
        full_validation=full_validation,
        min_epochs=min_epochs
    )

    stopped = False

    def monitor(epoch, weights):
        nonlocal stopped
        if not np.isfinite(weights).all():
            raise FloatingPointError(f"Invalid parameters at epoch {epoch + 1}")
        stopped = callback(epoch, weights)
        return stopped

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
        callback=monitor,
        stopping_threshold=stopping_threshold,
        lr_decay=lr_decay,
        decay_every=decay_every,
        rng=rng_optimizer
    )

    completed = len(optimizer_history)
    if stopped:
        reason = "patience"
    elif completed < epochs:
        reason = "stopping_threshold"
    else:
        reason = "max_epochs"

    # Keep the last iterate for comparison with the best validation epoch.
    best_epoch = history.get("best_epoch")
    selected = theta_trained
    if track_best:
        best = history.get("best_theta")
        if (not isinstance(best, np.ndarray) or best.shape != theta.shape
                or not np.isfinite(best).all() or best_epoch is None
                or not 1 <= best_epoch <= completed):
            raise ValueError("Missing or invalid best checkpoint")
        selected = best.copy()

    def evaluate(weights):
        if not np.isfinite(weights).all():
            raise FloatingPointError("Invalid model parameters")
        metrics = {
            "train_loss": network_loss(weights, Xt, Ct),
            "val_loss": network_loss(weights, Xv, Cv),
            "train_acc": network_accuracy(weights, Xt, Ct),
            "val_acc": network_accuracy(weights, Xv, Cv)
        }
        if not np.isfinite(list(metrics.values())).all():
            raise FloatingPointError("Invalid evaluation metrics")
        return metrics

    final_metrics = evaluate(theta_trained)
    metrics = evaluate(selected) if track_best else final_metrics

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
        "lr_decay": lr_decay,
        "decay_every": decay_every,
        "batch_size": batch_size,
        "epochs": epochs,
        "stopping_threshold": stopping_threshold,
        "patience": patience,
        "scale": scale,
        "sample": sample,
        "seed": seed,
        "num_parameters": theta.size,
        "epochs_completed": completed,
        "best_epoch": best_epoch,
        "min_epochs": min_epochs,
        "track_best": track_best,
        "full_validation": full_validation,
        "stopping_reason": reason,
        "duration_seconds": perf_counter() - start,
        "final_theta": theta_trained,
        **metrics,  # Existing metric names refer to the selected model.
        **{f"final_{key}": value for key, value in final_metrics.items()},
        "history": history,
        "optimizer_history": optimizer_history,
        "theta": selected,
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
    print("Stopping reason:", reason)
    print("Selected epoch:", best_epoch or completed)
    print("Selected model:", metrics)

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
