from experiments.part2_train import run_experiment
from experiments.results import save_results, plot_experiment


def run_depth_sweep():

    results = []

    for dataset in ["SwissRollData", "GMMData"]:
        for architecture in ["standard", "residual"]:
            for optimizer in ["sgd", "adam"]:
                for depth in [4, 8]:

                    result = run_experiment(
                        dataset=dataset,
                        architecture=architecture,
                        optimizer=optimizer,
                        depth=depth,
                        width=10,
                        residual_dim=5,
                        activation="tanh",
                        learning_rate=(
                            0.1 if optimizer == "sgd" else 0.01
                        ),
                        batch_size=64,
                        epochs=500,
                        stopping_threshold=0.0,
                        patience=500,
                        seed=42
                    )

                    results.append(result)

                    # Save numerical results after each experiment
                    save_results(
                        results,
                        "results/part2/depth_sweep/summary.csv"
                    )

                    # Save training curves
                    plot_experiment(
                        result,
                        "figures/part2/depth_sweep"
                    )


if __name__ == "__main__":
    run_depth_sweep()