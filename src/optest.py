import numpy as np
import matplotlib.pyplot as plt
import os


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
    plt.title(f"{optimizer_name} - {dataset_name} Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig(f"figures/{optimizer_name}_{dataset_name}_loss.png",
                dpi=300,
                bbox_inches="tight")
    plt.close()
    
    

    