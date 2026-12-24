from experiments.part2_train import run_experiment
from experiments.results import save_results, plot_experiment


CONFIGURATIONS = [
    ("SwissRollData", "standard", "sgd", 4, 0.1),
    ("SwissRollData", "standard", "adam", 8, 0.005),
    ("GMMData", "standard", "adam", 8, 0.001),
    ("GMMData", "residual", "adam", 8, 0.001),
]

BATCH_SIZES = [16, 128, 256]


def run_batch_sweep():

    results = []

    for dataset, architecture, optimizer, depth, lr in CONFIGURATIONS:

        for batch_size in BATCH_SIZES:

            result = run_experiment(
                dataset=dataset,
                architecture=architecture,
                optimizer=optimizer,
                depth=depth,
                width=10,
                residual_dim=5,
                activation="tanh",
                learning_rate=lr,
                batch_size=batch_size,
                epochs=500,
                stopping_threshold=0.0,
                patience=500,
                seed=42
            )

            results.append(result)

            save_results(
                results,
                "results/part2/batch_sweep/summary.csv"
            )

            plot_experiment(
                result,
                "figures/part2/batch_sweep"
            )


if __name__ == "__main__":
    run_batch_sweep()