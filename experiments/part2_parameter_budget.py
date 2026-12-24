from src.nn.architectures import (
    build_standard_network,
    build_residual_network
)
from experiments.part2_train import run_experiment
from experiments.results import save_results, plot_experiment
import argparse
from pathlib import Path


def count_parameters(
    input_dim,
    num_classes,
    architecture,
    depth,
    width,
    residual_dim=5
):
    if depth < 1:
        raise ValueError("Depth must be at least 1")

    # Parameters of the first Dense layer
    stem_params = width * input_dim + width  # weights + biases

    # Parameters of the hidden layers
    if architecture == "standard":

        hidden_params = (depth - 1) * (width * width + width)  # weights + biases

    elif architecture == "residual":

        hidden_params = (depth - 1) * residual_dim * (2 * width + 1)  # weights + biases

    else:
        raise ValueError("Invalid architecture")

    # Parameters of the Softmax head
    head_params = num_classes * (width + 1)  # weights + biases

    return stem_params + hidden_params + head_params


assert count_parameters(2, 2, "standard", 2, 10) == 162

assert count_parameters(2, 2, "standard", 4, 10) == 382

assert count_parameters(2, 2, "residual", 4, 10, 5) == 367

assert count_parameters(5, 5, "standard", 8, 10) == 885

assert count_parameters(5, 5, "residual", 8, 10, 5) == 850

print("All parameter count tests passed!")



def find_max_standard_width(input_dim, num_classes, depth):

    # Calculate the parameter budget
    budget = 100 * num_classes

    # Start with the smallest possible width
    width = 1

    while True:

        # Calculate the number of parameters
        num_params = count_parameters(
            input_dim=input_dim,
            num_classes=num_classes,
            architecture="standard",
            depth=depth,
            width=width
        )

        # Check if we exceeded the budget
        if num_params > budget:
            return width - 1  # Return the last valid width

        # Try the next width
        width += 1
        
        
# SwissRoll
assert find_max_standard_width(2, 2, 2) == 11
assert find_max_standard_width(2, 2, 4) == 6
assert find_max_standard_width(2, 2, 8) == 4

# GMM
assert find_max_standard_width(5, 5, 2) == 17
assert find_max_standard_width(5, 5, 4) == 10
assert find_max_standard_width(5, 5, 8) == 7

print("All width tests passed!")


def find_max_residual_dim(
    input_dim,
    num_classes,
    depth,
    width
):
    if depth < 2:
        raise ValueError("At least one residual block is required")

    # Calculate the parameter budget
    budget = 100 * num_classes

    # Start with the smallest internal dimension
    residual_dim = 1

    while True:

        num_params = count_parameters(
            input_dim=input_dim,
            num_classes=num_classes,
            architecture="residual",
            depth=depth,
            width=width,
            residual_dim=residual_dim
        )

        # Check if we exceeded the budget
        if num_params > budget:
            return residual_dim - 1  # Return the last valid internal dimension

        # Increase the internal dimension
        residual_dim += 1
        
# SwissRoll
assert find_max_residual_dim(2, 2, 2, 10) == 7
assert find_max_residual_dim(2, 2, 4, 8) == 3
assert find_max_residual_dim(2, 2, 8, 5) == 2

# GMM
assert find_max_residual_dim(5, 5, 2, 10) == 18
assert find_max_residual_dim(5, 5, 4, 10) == 6
assert find_max_residual_dim(5, 5, 8, 10) == 2

print("All residual dimension tests passed!")



def generate_standard_configs(input_dim, num_classes):

    configs = []

    for depth in range(1, 9):  # Depths from 1 to 8

        # Find the maximum allowed width
        width = find_max_standard_width(
            input_dim=input_dim,
            num_classes=num_classes,
            depth=depth
        )

        # Calculate the number of parameters
        num_params = count_parameters(
            input_dim=input_dim,
            num_classes=num_classes,
            architecture="standard",
            depth=depth,
            width=width
        )

        config = {
            "architecture": "standard",
            "depth": depth,
            "width": width,
            "num_params": num_params
        }

        configs.append(config)

    return configs


def generate_residual_configs(
    input_dim,
    num_classes,
    depths,
    widths
):
    configs = []

    for depth in depths:

        for width in widths:

            # Find the maximum allowed internal width
            residual_dim = find_max_residual_dim(
                input_dim=input_dim,
                num_classes=num_classes,
                depth=depth,
                width=width
            )

            # Skip invalid architectures
            if residual_dim < 1:
                continue

            # Calculate the total number of parameters
            num_params = count_parameters(
                input_dim=input_dim,
                num_classes=num_classes,
                architecture="residual",
                depth=depth,
                width=width,
                residual_dim=residual_dim
            )

            config = {
                "architecture": "residual",
                "depth": depth,
                "width": width,
                "residual_dim": residual_dim,
                "num_params": num_params
            }

            configs.append(config)

    return configs




def verify_configs(input_dim, num_classes, configs):

    budget = 100 * num_classes

    for config in configs:

        if config["architecture"] == "standard":
            #  Build a standard network
            network = build_standard_network(
                input_dim=input_dim,
                hidden_dim=config["width"],
                num_classes=num_classes,
                depth=config["depth"],
                activation="tanh"
            )

        elif config["architecture"] == "residual":
            #  Build a residual network
            network = build_residual_network(
                input_dim=input_dim,
                hidden_dim=config["width"],
                residual_dim=config["residual_dim"],
                num_classes=num_classes,
                depth=config["depth"],
                activation="tanh"
            )

        #  Get the actual parameter count
        actual_params = network.layout.num_params

        # Verify the mathematical formula
        assert actual_params == config["num_params"]

        # Verify the budget constraint
        assert actual_params <= budget

    print("All configurations verified!")



RATES = {
    "SwissRollData": {"sgd": 0.1, "adam": 0.005},
    "GMMData": {"sgd": 0.1, "adam": 0.001}
}
BUDGETS = {"SwissRollData": 200, "GMMData": 500}


def run_budget_experiments(dataset, configs, epochs, output_name, *,
                           min_epochs=200, patience=100, lr_decay=1.0,
                           decay_every=50, root="."):
    # Keep previous runs, including their plots.
    folder = Path("part2/parameter_budget") / output_name / dataset
    tables = Path(root) / "results" / folder
    figures = Path(root) / "figures" / folder
    run = 1
    while (tables / f"run_{run}").exists() or (figures / f"run_{run}").exists():
        run += 1

    summary = tables / f"run_{run}" / "summary.csv"
    print("Summary:", summary)
    results = []
    for config in configs:
        for optimizer in ("sgd", "adam"):
            result = run_experiment(
                dataset=dataset,
                architecture=config["architecture"],
                depth=config["depth"],
                width=config["width"],
                residual_dim=config.get("residual_dim", 5),
                optimizer=optimizer,
                learning_rate=RATES[dataset][optimizer],
                lr_decay=lr_decay,
                decay_every=decay_every,
                epochs=epochs,
                min_epochs=min_epochs,
                patience=patience,
                sample=1000,
                full_validation=False,
                track_best=True
            )

            assert result["num_parameters"] == config["num_params"]
            assert result["num_parameters"] <= BUDGETS[dataset]
            results.append(result)
            save_results(results, summary)

            name = (f"{result['architecture']}_{optimizer}_d{result['depth']}"
                    f"_w{result['width']}_r{result['residual_dim']}")
            plot_experiment(result, figures / f"run_{run}", experiment_name=name)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    mode = parser.parse_args().mode

    # Standard network configurations
    swiss_configs = generate_standard_configs(2, 2)
    gmm_configs = generate_standard_configs(5, 5)

    # Residual network configurations
    swiss_residual_configs = generate_residual_configs(
        input_dim=2,
        num_classes=2,
        depths=range(2, 9),
        widths=[5, 8, 10]
    )

    gmm_residual_configs = generate_residual_configs(
        input_dim=5,
        num_classes=5,
        depths=range(2, 9),
        widths=[5, 8, 10]
    )

    # Combine configurations
    swiss_all_configs = swiss_configs + swiss_residual_configs
    gmm_all_configs = gmm_configs + gmm_residual_configs

    # Verify parameter counts
    verify_configs(2, 2, swiss_all_configs)
    verify_configs(5, 5, gmm_all_configs)

    # Print the number of configurations
    print("SwissRoll configurations:", len(swiss_all_configs))
    print("GMM configurations:", len(gmm_all_configs))

    # Each configuration will use SGD and Adam
    total_experiments = 2 * (
        len(swiss_all_configs) + len(gmm_all_configs)
    )

    print("Total experiments:", total_experiments)
    
    # Select two representative architectures per dataset
    swiss_pilot_configs = [
        swiss_configs[2],
        swiss_residual_configs[7]
    ]

    gmm_pilot_configs = [
        gmm_configs[2],
        gmm_residual_configs[7]
    ]

    assert total_experiments == 116
    if mode == "pilot":
        options = dict(epochs=50, min_epochs=20, patience=10, output_name=mode)
        swiss, gmm = swiss_pilot_configs, gmm_pilot_configs
    else:
        options = dict(epochs=500, output_name=mode)
        swiss, gmm = swiss_all_configs, gmm_all_configs

    run_budget_experiments("SwissRollData", swiss, **options)
    run_budget_experiments("GMMData", gmm, **options)


if __name__ == "__main__":
    main()
