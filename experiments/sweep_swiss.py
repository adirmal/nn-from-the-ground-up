import numpy as np

from src.optimization import stochastic_grad_descent, adam_sgd
from src.softmax import softmax_loss_and_gradient, accuracy
from src.data import load_dataset
from src.tracker import make_tracker
from test.optimization_test import plot_history

learning_rates = [0.001, 0.01, 0.1, 0.5]
batch_sizes = [16, 64, 256]

optimizers = {
    "SGD": stochastic_grad_descent,
    "Adam": adam_sgd
}


if __name__ == "__main__":

    dataset_name = "SwissRollData"
    Xt, Ct, Xv, Cv = load_dataset("SwissRollData")
    
    results = [] 	# Store all experiment results
    
    	# Track the best experiment and its history
    best_val_acc = -np.inf
    best_result = None
    best_history = None
    
    
    	# Test different optimizers and hyperparameters
    for optimizer_name, optimizer in optimizers.items():

        for learning_rate in learning_rates:

            for batch_size in batch_sizes:
                print(f"Running {optimizer_name}, "
                                      f"LR={learning_rate}, Batch={batch_size}")
                np.random.seed(42) # Use the same random seed for reproducibility
                W = np.zeros((Xt.shape[0], Ct.shape[0]))  # Initialize weights to zeros
                callback, history = make_tracker(Xt, Ct, Xv, Cv, patience=25)
                W_final, optimizer_history = optimizer(
                    W, Xt, Ct,
                    grad_func=softmax_loss_and_gradient,
                    epochs=100,
                    learning_rate=learning_rate,
                    batch_size=batch_size,
                    callback=callback,
                    stopping_threshold=0,
                    lr_decay=0.5,
                    decay_every=20
                )
                final_val_acc = accuracy(W_final, Xv, Cv) 	# Calculate accuracy on the full validation set
                result = {
                    "optimizer": optimizer_name,
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                    "final_val_acc": final_val_acc
                }
                results.append(result)
                if final_val_acc > best_val_acc: # Keep the experiment with the highest final validation accuracy
                    best_val_acc = final_val_acc
                    best_result = result
                    best_history = history

                print(f"Final validation accuracy: {final_val_acc:.2f}%")
    
    print("Total experiments:", len(results))
    
    print("\nResults:")

    print(f"{'Optimizer':<12} {'LR':<10} {'Batch':<10} {'Val Accuracy':<15}")

    for result in results:

        print(f"{result['optimizer']:<12} "
            f"{result['learning_rate']:<10} "
            f"{result['batch_size']:<10} "
            f"{result['final_val_acc']:.2f}%")
        
    print("\nBest experiment:")
    print(best_result)

    plot_history(
        best_history,
        dataset_name,
        best_result["optimizer"] + "_best"
    )
               
                

                