import numpy as np
import matplotlib.pyplot as plt
import os


def jacobian_transpose_test(func, q, U, G, rng, name):
    """
    Verify the Jacobian transpose times vector.

    func: Layer forward function.
    q: Variable being tested.
    U: Random upstream gradient.
    G: Result of the backward pass.
    rng: Random number generator.
    name: Test name.
    """

    # Generate a random perturbation direction
    D = rng.normal(size=q.shape)
    D = D / np.linalg.norm(D)

    # Calculate the original scalar function value
    g0 = np.sum(U * func(q))

    # Calculate the directional derivative
    inner_product = np.sum(G * D)

    first_errors = []
    second_errors = []

    epsilon = 0.1

    for k in range(1, 9):

        epsilon_k = epsilon * 0.5**k

        # Perturb the tested variable
        q_new = q + epsilon_k * D

        # Evaluate the perturbed scalar function
        g_new = np.sum(U * func(q_new))

        # First-order Taylor approximation
        predicted_g = g0 + epsilon_k * inner_product

        # Calculate errors
        first_error = abs(g_new - g0)
        second_error = abs(g_new - predicted_g)

        first_errors.append(first_error)
        second_errors.append(second_error)

    _report_results(
        first_errors,
        second_errors,
        name,
        "Jacobian Transpose Test"
    )


def gradient_test(func, q, G, rng, name):
    """
    Verify the gradient of a scalar objective function.

    func: Scalar objective function.
    q: Network parameter vector.
    G: Gradient of the objective function.
    rng: Random number generator.
    name: Test name.
    """

    # Generate a random perturbation direction
    D = rng.normal(size=q.shape)
    D = D / np.linalg.norm(D)

    # Calculate the original function value
    g0 = func(q)

    # Calculate the directional derivative
    inner_product = np.sum(G * D)

    first_errors = []
    second_errors = []

    epsilon = 0.1

    for k in range(1, 9):

        epsilon_k = epsilon * 0.5**k

        # Perturb the network parameters
        q_new = q + epsilon_k * D

        # Evaluate the perturbed function
        g_new = func(q_new)

        # First-order Taylor approximation
        predicted_g = g0 + epsilon_k * inner_product

        # Calculate errors
        first_error = abs(g_new - g0)
        second_error = abs(g_new - predicted_g)

        first_errors.append(first_error)
        second_errors.append(second_error)

    _report_results(
        first_errors,
        second_errors,
        name,
        "Gradient Test"
    )


def _report_results(first_errors, second_errors, name, test_type):
    """
    Calculate error ratios, print results and save the plot.
    """

    first_errors = np.array(first_errors)
    second_errors = np.array(second_errors)

    # Calculate error ratios
    first_ratios = np.divide(
        first_errors[:-1],
        first_errors[1:],
        out=np.full_like(first_errors[:-1], np.nan),
        where=first_errors[1:] != 0
    )

    second_ratios = np.divide(
        second_errors[:-1],
        second_errors[1:],
        out=np.full_like(second_errors[:-1], np.nan),
        where=second_errors[1:] != 0
    )

    # Print results
    print(f"\n{test_type} - {name}")
    print("First error ratios:", first_ratios)
    print("Second error ratios:", second_ratios)

    # Plot the errors
    iterations = np.arange(1, len(first_errors) + 1)

    plt.figure()

    plt.semilogy(
        iterations,
        first_errors,
        label="Zero order approximation"
    )

    plt.semilogy(
        iterations,
        second_errors,
        label="First order approximation"
    )

    plt.xlabel("k")
    plt.ylabel("Error")
    plt.title(f"{test_type} - {name}")
    plt.legend()
    plt.grid(True)

    # Save the plot
    os.makedirs("figures/part2", exist_ok=True)

    plt.savefig(
        f"figures/part2/{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()