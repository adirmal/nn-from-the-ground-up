from experiments.part2_train import run_experiment
from experiments.results import save_results, plot_experiment


def main():
    configs = [
        dict(
            dataset="SwissRollData",
            architecture="standard",
            optimizer="adam",
            depth=5,
            width=6,
            learning_rate=0.005
        ),
        dict(
            dataset="SwissRollData",
            architecture="residual",
            optimizer="adam",
            depth=6,
            width=10,
            residual_dim=1,
            learning_rate=0.005
        ),
        dict(
            dataset="GMMData",
            architecture="standard",
            optimizer="sgd",
            depth=2,
            width=17,
            learning_rate=0.1
        ),
        dict(
            dataset="GMMData",
            architecture="residual",
            optimizer="sgd",
            depth=3,
            width=10,
            residual_dim=9,
            learning_rate=0.1
        )
    ]

    results = []

    for config in configs:
        result = run_experiment(
            **config,
            epochs=500,
            min_epochs=200,
            patience=100,
            batch_size=64,
            seed=42,
            activation="tanh",
            sample=1000,
            full_validation=False,
            track_best=True,
            lr_decay=0.8,
            decay_every=50
        )

        results.append(result)

        name = (
            f"{config['dataset']}_"
            f"{config['architecture']}_"
            f"{config['optimizer']}"
        )

        save_results(
            results,
            "results/part2/decay/summary.csv"
        )

        plot_experiment(
            result,
            "figures/part2/decay",
            experiment_name=name
        )


if __name__ == "__main__":
    main()