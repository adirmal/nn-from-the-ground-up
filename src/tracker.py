import numpy as np
from src.softmax import softmax_loss_and_gradient, accuracy


def make_tracker(
    Xt, Ct, Xv, Cv,
    sample=1000,
    patience=10,
    loss_func=None,
    accuracy_func=None,
    rng=None,
    track_best=False,
    full_validation=False,
    min_epochs=0
):
    if rng is None:
        rng = np.random

    if loss_func is None:
        def loss_func(W, X, C):
            loss, _ = softmax_loss_and_gradient(W, X, C)
            return loss

    if accuracy_func is None:
        accuracy_func = accuracy
    # Randomly select training indices
    train_indices = rng.choice(
        Xt.shape[1],
        size=min(sample, Xt.shape[1]),
        replace=False
    )
    # Randomly select validation indices
    val_indices = rng.choice(
        Xv.shape[1], 
        size=min(sample, Xv.shape[1]), 
        replace=False
    )

    # Create training subsample
    Xt_sample =  Xt[:, train_indices]
    Ct_sample = Ct[:, train_indices]

    # Create validation subsample
    if full_validation:
        Xv_sample = Xv
        Cv_sample = Cv
    else:
        Xv_sample = Xv[:, val_indices]
        Cv_sample = Cv[:, val_indices]
    
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }
    if track_best:
        history["best_theta"] = None
        history["best_epoch"] = None

    best_val_acc = -np.inf
    best_val_loss = np.inf
    epochs_without_improvement = 0

    def callback(epoch, W):
        nonlocal best_val_acc, best_val_loss, epochs_without_improvement

        # Calculate training loss
        train_loss = loss_func(W, Xt_sample, Ct_sample)

        # Calculate validation loss
        val_loss = loss_func(W, Xv_sample, Cv_sample)

        # Calculate training accuracy
        train_acc = accuracy_func(W, Xt_sample, Ct_sample)

        # Calculate validation accuracy
        val_acc = accuracy_func(W, Xv_sample, Cv_sample)

        # Store metrics
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        # Check whether the model improved
        improved = val_acc > best_val_acc or (
            track_best
            and val_acc == best_val_acc
            and val_loss < best_val_loss
        )

        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss

            # Reset the patience counter
            epochs_without_improvement = 0

            # Save the best model parameters
            if track_best:
                history["best_theta"] = W.copy()
                history["best_epoch"] = epoch + 1

        elif epoch + 1 > min_epochs:

            # Count epochs without improvement
            epochs_without_improvement += 1

        # Check the early stopping condition
        return (
            epoch + 1 > min_epochs
            and epochs_without_improvement >= patience
        )
        
    return callback, history



if __name__ == "__main__":
    from src.optimization import stochastic_grad_descent

    from src.data import load_dataset

    Xt, Ct, Xv, Cv = load_dataset("SwissRollData")

    W = np.random.rand(Xt.shape[0], Ct.shape[0])

    callback, history = make_tracker(
        Xt, Ct, Xv, Cv, patience=3
    )

    W_final, optimizer_history = stochastic_grad_descent(
        W, Xt, Ct,
        grad_func=softmax_loss_and_gradient,
        epochs=100,
        learning_rate=0.1,
        batch_size=64,
        callback=callback
    )

    print(history)
    
    print("Number of epochs:", len(history["train_acc"]))
    print("Training accuracy:", history["train_acc"])
    print("Validation accuracy:", history["val_acc"])
    print("Training loss:", history["train_loss"])
    print("Validation loss:", history["val_loss"])
