import numpy as np
import matplotlib.pyplot as plt
import os

from src.optimization import stochastic_grad_descent, adam_sgd
from src.softmax import softmax_loss_and_gradient
from src.data import load_dataset
from src.tracker import make_tracker





def plot_history(history, dataset_name, optimizer_name):
   
    os.makedirs("figures", exist_ok=True) #this line is creating a directory named "figures" if it doesn't already exist. The exist_ok=True argument prevents an error if the directory already exists.

    num_epochs = len(history["train_acc"])

    epochs = np.arange(1, num_epochs + 1) #the line is creating an array of epoch numbers from 1 to the total number of epochs, which will be used as the x-axis for plotting accuracy over epochs.

    # Accuracy plot
    plt.figure()

    plt.plot(epochs, history["train_acc"], label="Train Accuracy") #this line is plotting the training accuracy over epochs
    plt.plot(epochs, history["val_acc"], label="Validation Accuracy") #this line is plotting the validation accuracy over epochs

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100) #easier to read
    plt.title(f"{optimizer_name} - {dataset_name} Accuracy")
    plt.legend()
    plt.grid(True)

    # Save the figure
    plt.savefig( #plt.savefig() is a function from the matplotlib library that saves the current figure to a file. In this case, it saves the accuracy plot as a PNG image in the "figures" directory, with a filename that includes the optimizer name and dataset name.
    f"figures/{optimizer_name}_{dataset_name}_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)
    plt.close()
    
    # Loss plot
    plt.figure()

    plt.plot(epochs, history["train_loss"], label="Train Loss") #this line is plotting the training loss over epochs
    plt.plot(epochs, history["val_loss"], label="Validation Loss") #this line is plotting the validation loss over epochs

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.ticklabel_format(axis="y", style="plain",
                     useOffset=False) #it shows the exact values on the y axis
    plt.title(f"{optimizer_name} - {dataset_name} Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig(f"figures/{optimizer_name}_{dataset_name}_loss.png",
                dpi=300,
                bbox_inches="tight")
    plt.close()
    
    
    

if __name__ == "__main__":

    datasets = ["SwissRollData", "GMMData"]

    for dataset_name in datasets:

        Xt, Ct, Xv, Cv = load_dataset(dataset_name)

        # Initialize weights to zeros
        W = np.zeros((Xt.shape[0], Ct.shape[0]))

        # Create tracker
        callback, history = make_tracker(
            Xt, Ct, Xv, Cv,
            patience=25
        )

        # Train the model using SGD
        W_final, optimizer_history = stochastic_grad_descent(
            W, Xt, Ct,
            grad_func=softmax_loss_and_gradient,
            epochs=200,
            learning_rate=0.01,
            batch_size=64,
            callback=callback,
            stopping_threshold=0,
            lr_decay=0.5,
            decay_every=20
        )

        # Plot training results
        plot_history(history, dataset_name, "SGD")

        print("Dataset:", dataset_name)
        print("Number of epochs:", len(history["train_acc"]))
        print("Final training accuracy:", history["train_acc"][-1])
        print("Final validation accuracy:", history["val_acc"][-1])
