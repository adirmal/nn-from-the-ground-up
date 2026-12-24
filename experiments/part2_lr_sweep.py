from experiments.part2_train import run_experiment
from experiments.results import save_results, plot_experiment


CONFIGURATIONS = [
    ("SwissRollData", "standard", "sgd", 4),
    ("SwissRollData", "standard", "adam", 8),
    ("GMMData", "standard", "adam", 8),
    ("GMMData", "residual", "adam", 8),
]

LEARNING_RATES = {
    "sgd": [0.01, 0.05, 0.2, 0.5],
    "adam": [0.0005, 0.001, 0.005, 0.02],
}

def run_lr_sweep():

    results = []

    for dataset, architecture, optimizer, depth in CONFIGURATIONS:

        # Get the learning rates for this optimizer
        learning_rates = LEARNING_RATES[optimizer]

        for lr in learning_rates:

            result = run_experiment(
                dataset=dataset,
                architecture=architecture,
                optimizer=optimizer,
                depth=depth,
                width=10,
                residual_dim=5,
                activation="tanh",
                learning_rate=lr,
                batch_size=64,
                epochs=500,
                stopping_threshold=0.0,
                patience=500,
                seed=42
            )

            #  Append the experiment result
            results.append(result)

            #  Save the numerical results
            save_results(
                results,
                "results/part2/lr_sweep/summary.csv"
            )
            # Save the training plots
            plot_experiment(
                result,
                "figures/part2/lr_sweep"
            )


if __name__ == "__main__":
    run_lr_sweep()