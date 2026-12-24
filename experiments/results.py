import csv
from pathlib import Path
import matplotlib.pyplot as plt

def summarize_result(result):

    fields = [
        "dataset",
        "architecture",
        "optimizer",
        "depth",
        "width",
        "residual_dim",
        "activation",
        "learning_rate",
        "batch_size",
        "epochs",
        "stopping_threshold",
        "patience",
        "scale",
        "sample",
        "seed",
        "num_parameters",
        "epochs_completed",
        "train_loss",
        "val_loss",
        "train_acc",
        "val_acc"
    ]

    summary = {}

    for field in fields:
        summary[field] = result[field]
    

    for key in ("best_epoch", "min_epochs", "track_best", "full_validation",
                "stopping_reason", "duration_seconds", "lr_decay", "decay_every"):
        summary[key] = result.get(key)
    for metric in ("train_loss", "val_loss", "train_acc", "val_acc"):
        summary[f"final_{metric}"] = result.get(f"final_{metric}", result[metric])
    return summary


def save_results(results, filepath):

    # Convert the file path to a Path object
    filepath = Path(filepath)

    # Create the output directory if needed
    filepath.parent.mkdir(parents=True, exist_ok=True)

    #  Summarize each experiment
    summaries = []

    for result in results:
        summary = summarize_result(result)
        summaries.append(summary)

    if not summaries:
        raise ValueError("No results to save. The summaries list is empty.")
    
    #  Get the column names
    fields = list(summaries[0].keys()) 

    # Write the results to a CSV file
    with open(filepath, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=fields)

        writer.writeheader()
        writer.writerows(summaries)
        
def plot_experiment(result, output_dir, experiment_name=None):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    history = result["history"]

    # Create shared plot title details
    title_details = (
        f"{result['dataset']} | "
        f"{result['architecture'].capitalize()} | "
        f"{'SGD' if result['optimizer'].lower() == 'sgd' else result['optimizer'].capitalize()} | "
        f"Depth={result['depth']} | "
        f"Width={result['width']} | "
        f"Params={result['num_parameters']}"
        f" | LR={result['learning_rate']} | "
        f"Batch={result['batch_size']} | "
    )

    # Create experiment name
    experiment_name = experiment_name or (
        f"{result['dataset']}_"
        f"{result['architecture']}_"
        f"{result['optimizer']}_"
        f"depth{result['depth']}_"
        f"width{result['width']}_"
        f"res{result['residual_dim']}_"
        f"{result['activation']}_"
        f"lr{result['learning_rate']}_"
        f"batch{result['batch_size']}_"
        f"epochs{result['epochs']}_"
        f"scale{result['scale']}_"
        f"patience{result['patience']}_"
        f"threshold{result['stopping_threshold']}_"
        f"sample{result['sample']}_"
        f"seed{result['seed']}"
    )

    # Create the epochs axis
    epochs = range(1, result["epochs_completed"] + 1)

    # Plot training and validation loss
    plt.figure(figsize=(8, 5))

    plt.plot(epochs, history["train_loss"],
             label="Training Loss")

    plt.plot(epochs, history["val_loss"],
             label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Training and Validation Loss\n{title_details}")
    if result.get("best_epoch"):
        plt.axvline(result["best_epoch"], color="gray", linestyle="--", label="Best epoch")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Save the loss figure
    loss_path = output_dir / f"{experiment_name}_loss.png"

    plt.savefig(loss_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Plot training and validation accuracy
    plt.figure(figsize=(8, 5))

    plt.plot(epochs, history["train_acc"],
             label="Training Accuracy")

    plt.plot(epochs, history["val_acc"],
             label="Validation Accuracy")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Training and Validation Accuracy\n{title_details}")
    if result.get("best_epoch"):
        plt.axvline(result["best_epoch"], color="gray", linestyle="--", label="Best epoch")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Save the accuracy figure
    accuracy_path = output_dir / f"{experiment_name}_accuracy.png"

    plt.savefig(accuracy_path, dpi=300, bbox_inches="tight")
    plt.close()
